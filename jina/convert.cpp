// CPU-only converter for the pinned Jina Decision v1 ModelOpt NVFP4 checkpoint.
// Run via convert.sh. The input files are verified before any weights are read.
#include "llama.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <vector>

using json = nlohmann::json;
using bytes = std::vector<uint8_t>;
using dims = std::vector<int64_t>;
using std::string;

static void require(bool ok, const string & message) {
    if (!ok) throw std::runtime_error(message);
}

static string read_text(const string & path) {
    std::ifstream in(path, std::ios::binary);
    require(in.good(), "Cannot open " + path);
    return {std::istreambuf_iterator<char>(in), {}};
}

struct tensor {
    std::ifstream * file;
    int64_t offset, size;
    dims shape;
    string dtype;

    bytes read(const string & type, int64_t count) const {
        require(type == dtype && size == count, "Unexpected SafeTensors dtype or byte count");
        bytes data(size);
        file->seekg(offset);
        file->read(reinterpret_cast<char *>(data.data()), size);
        require(file->good(), "Truncated tensor");
        return data;
    }
};

struct checkpoint {
    std::ifstream files[4];
    std::map<string, tensor> tensors;

    checkpoint() {
        const string prefix = "model.language_model.";
        for (int i = 0; i < 4; ++i) {
            auto & in = files[i];
            const string name = "weights/model-0000" + std::to_string(i + 1) + "-of-00004.safetensors";
            in.open(name, std::ios::binary | std::ios::ate);
            const int64_t length = in.tellg();
            in.seekg(0);
            uint64_t n = 0;
            in.read(reinterpret_cast<char *>(&n), 8);
            require(in.good() && n > 0 && n < 16 * 1024 * 1024, "Bad header in " + name);
            string raw(n, ' ');
            in.read(raw.data(), n);
            const auto header = json::parse(raw);
            for (auto it = header.begin(); it != header.end(); ++it) {
                string key = it.key();
                if (key.find(prefix) == 0) key.erase(0, prefix.size());
                else if (key != "marker_head.weight") continue;
                const auto & v = it.value();
                const auto offsets = v.at("data_offsets").get<dims>();
                require(offsets.size() == 2 && offsets[0] >= 0 && offsets[1] > offsets[0] &&
                        offsets[1] <= length - 8 - int64_t(n), "Invalid offsets for " + key);
                tensor t{&in, int64_t(n) + 8 + offsets[0], offsets[1] - offsets[0],
                         v.at("shape").get<dims>(), v.at("dtype").get<string>()};
                require(tensors.emplace(key, t).second, "Duplicate " + key);
            }
        }
    }

    // Four groups of 16 weights per block. Preserve both scale levels and
    // rearrange the two 4-bit values in each byte for the AVX2 kernels.
    void projection(std::ostream & out, const string & name, int rows, int cols) {
        const auto w = tensors.at(name + ".weight").read("U8", rows * cols / 2);
        const auto s = tensors.at(name + ".weight_scale").read("F8_E4M3", rows * cols / 16);
        const auto scale = tensors.at(name + ".weight_scale_2").read("F32", 4);
        float outer;
        std::memcpy(&outer, scale.data(), 4);
        require(outer > 0 && std::isfinite(outer) && *std::max_element(s.begin(), s.end()) < 127,
                "Invalid scale in " + name);
        const int stride = 4 + 36 * (cols / 64);
        bytes packed(rows * stride);
        for (int r = 0; r < rows; ++r) {
            auto * dst = packed.data() + r * stride;
            std::memcpy(dst, scale.data(), 4);
            dst += 4;
            for (int b = 0; b < cols / 64; ++b, dst += 36) {
                const int block = r * (cols / 64) + b;
                std::memcpy(dst, s.data() + 4 * block, 4);
                for (int g = 0; g < 4; ++g) {
                    const auto * src = w.data() + 32 * block + g * 8;
                    auto * q = dst + 4 + g * 8;
                    for (int j = 0; j < 4; ++j) {
                        q[2*j]   = (src[j] & 15) | ((src[j+4] & 15) << 4);
                        q[2*j+1] = (src[j] >> 4) | (src[j+4] & 240);
                    }
                }
            }
        }
        out.write(reinterpret_cast<const char *>(packed.data()), packed.size());
    }
};

static void strings(gguf_context * gg, const char * key, const std::vector<string> & data) {
    std::vector<const char *> ptr;
    for (const auto & s : data) ptr.push_back(s.c_str());
    gguf_set_arr_str(gg, key, ptr.data(), int(ptr.size()));
}

static void metadata(gguf_context * gg, const json & h) {
    require(h.at("num_hidden_layers") == 30 && h.at("num_experts") == 128 &&
            h.at("top_k_experts") == 8 && h.at("hidden_size") == 2816 &&
            h.at("moe_intermediate_size") == 704, "Not Jina Decision v1");
    const auto config = json::parse(read_text("weights/decision_config.json"));
    gguf_set_val_str(gg, "general.architecture", "gemma4");
    gguf_set_val_str(gg, "general.name", "Jina Decision v1 NVFP4 text");
    gguf_set_val_str(gg, "gemma4.decision.type", "jina");
    for (const char * key : {"choice", "score", "noul"}) {
        const float temp = config.at("temperatures").at(key).get<float>();
        require(temp > 0 && std::isfinite(temp), string("Invalid temperature for ") + key);
        gguf_set_val_f32(gg, (string("gemma4.decision.temperature.") + key).c_str(), temp);
    }
    gguf_set_val_str(gg, "tokenizer.chat_template.systemone", read_text("jina/systemone.jinja").c_str());
    gguf_set_val_u32(gg, "general.file_type", LLAMA_FTYPE_MOSTLY_NVFP4_KS);
    gguf_set_val_u32(gg, "gemma4.context_length", h.at("max_position_embeddings"));
    gguf_set_val_u32(gg, "gemma4.embedding_length", 2816);
    gguf_set_val_u32(gg, "gemma4.block_count", 30);
    gguf_set_val_u32(gg, "gemma4.attention.head_count", 16);
    gguf_set_val_f32(gg, "gemma4.attention.layer_norm_rms_epsilon", h.at("rms_norm_eps"));
    gguf_set_val_u32(gg, "gemma4.feed_forward_length", 2112);
    gguf_set_val_u32(gg, "gemma4.expert_count", 128);
    gguf_set_val_u32(gg, "gemma4.expert_used_count", 8);
    gguf_set_val_u32(gg, "gemma4.expert_feed_forward_length", 704);
    gguf_set_val_u32(gg, "gemma4.embedding_length_per_layer_input", 0);
    int32_t kv[30];
    bool swa[30];
    for (int i = 0; i < 30; ++i) {
        swa[i] = h.at("layer_types").at(i) == "sliding_attention";
        kv[i] = swa[i] ? 8 : 2;
    }
    gguf_set_arr_data(gg, "gemma4.attention.head_count_kv", GGUF_TYPE_INT32, kv, 30);
    gguf_set_val_u32(gg, "gemma4.attention.sliding_window", h.at("sliding_window"));
    gguf_set_arr_data(gg, "gemma4.attention.sliding_window_pattern", GGUF_TYPE_BOOL, swa, 30);
    gguf_set_val_u32(gg, "gemma4.attention.shared_kv_layers", 0);
    gguf_set_val_u32(gg, "gemma4.attention.key_length", 512);
    gguf_set_val_u32(gg, "gemma4.attention.value_length", 512);
    gguf_set_val_u32(gg, "gemma4.attention.key_length_swa", 256);
    gguf_set_val_u32(gg, "gemma4.attention.value_length_swa", 256);
    gguf_set_val_u32(gg, "gemma4.rope.dimension_count", 512);
    gguf_set_val_u32(gg, "gemma4.rope.dimension_count_swa", 256);
    gguf_set_val_f32(gg, "gemma4.rope.freq_base", 1000000.f);
    gguf_set_val_f32(gg, "gemma4.rope.freq_base_swa", 10000.f);
    gguf_set_val_f32(gg, "gemma4.final_logit_softcapping", 0.f);

    const auto tokenizer = json::parse(read_text("weights/tokenizer.json"));
    const auto & vocab = tokenizer.at("model").at("vocab");
    std::vector<string> tokens(262411), merges;
    std::vector<int32_t> types(tokens.size(), 1);
    std::vector<float> scores(tokens.size(), 0);
    for (auto it = vocab.begin(); it != vocab.end(); ++it) tokens.at(it.value().get<size_t>()) = it.key();
    for (const auto & t : tokenizer.at("added_tokens")) {
        const auto id = t.at("id").get<size_t>();
        tokens.at(id) = t.at("content").get<string>();
        types.at(id) = t.at("special").get<bool>() ? 3 : 4;
    }
    types[3] = 2;
    require(tokens[262144] == "<|choice_0|>" && tokens.back() == "<|no|>" &&
            std::none_of(tokens.begin(), tokens.end(), [](const string & s){ return s.empty(); }),
            "Unexpected marker vocabulary");
    for (const auto & m : tokenizer.at("model").at("merges")) {
        merges.push_back(m.is_string() ? m.get<string>() : m.at(0).get<string>() + " " + m.at(1).get<string>());
    }
    gguf_set_val_str(gg, "tokenizer.ggml.model", "gemma4");
    strings(gg, "tokenizer.ggml.tokens", tokens);
    gguf_set_arr_data(gg, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), int(scores.size()));
    gguf_set_arr_data(gg, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), int(types.size()));
    strings(gg, "tokenizer.ggml.merges", merges);
    gguf_set_val_u32(gg, "tokenizer.ggml.bos_token_id", 2);
    gguf_set_val_u32(gg, "tokenizer.ggml.eos_token_id", 1);
    gguf_set_val_u32(gg, "tokenizer.ggml.unknown_token_id", 3);
    gguf_set_val_u32(gg, "tokenizer.ggml.padding_token_id", 0);
    gguf_set_val_bool(gg, "tokenizer.ggml.add_bos_token", true);
    gguf_set_val_bool(gg, "tokenizer.ggml.add_space_prefix", false);
}

using writer = std::function<void(std::ostream &)>;
static void convert(std::ostream & out) {
    checkpoint src;
    auto h = json::parse(read_text("weights/config.json")).at("text_config");
    std::unique_ptr<gguf_context, decltype(&gguf_free)> gg(gguf_init_empty(), gguf_free);
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({1024 * ggml_tensor_overhead(), nullptr, true}), ggml_free);
    require(ctx && gg, "Cannot allocate GGUF metadata");
    metadata(gg.get(), h);
    std::vector<std::pair<size_t, writer>> plan;
    auto add = [&](const string & name, ggml_type type, dims shape, writer write) {
        require(!shape.empty() && shape.size() <= 3, name);
        for (auto dim : shape) require(dim > 0 && dim <= 262411, name);
        auto * t = ggml_new_tensor(ctx.get(), type, int(shape.size()), shape.data());
        ggml_set_name(t, name.c_str());
        gguf_add_tensor(gg.get(), t);
        plan.emplace_back(ggml_nbytes(t), write);
    };
    auto dense = [&](const string & key, const string & name) {
        const auto t = src.tensors.at(key);
        auto shape = t.shape;
        std::reverse(shape.begin(), shape.end());
        const bool fp32 = shape.size() == 1 || key.find("router") != string::npos || key == "marker_head.weight";
        add(name, fp32 ? GGML_TYPE_F32 : GGML_TYPE_BF16, shape, [=](std::ostream & f) {
            auto raw = t.read("BF16", t.size);
            if (!fp32) {
                f.write(reinterpret_cast<const char *>(raw.data()), raw.size());
                return;
            }
            require(raw.size() % 2 == 0, key);
            std::vector<uint32_t> words(raw.size()/2);
            for (size_t j = 0; j < words.size(); ++j) {
                words[j] = (uint32_t(raw[2*j]) << 16) | (uint32_t(raw[2*j+1]) << 24);
            }
            f.write(reinterpret_cast<const char *>(words.data()), words.size() * sizeof(uint32_t));
        });
    };
    add("token_embd.weight", GGML_TYPE_BF16, {2816, 262411}, [&](std::ostream & f) {
        for (const auto * key : {"embed_tokens.weight", "embed_tokens.fusion_embedding.weight"}) {
            const auto & t = src.tensors.at(key);
            require(t.dtype == "BF16", key);
            t.file->seekg(t.offset);
            bytes buf(4 * 1024 * 1024);
            for (int64_t left = t.size; left > 0;) {
                const auto n = std::min<int64_t>(left, buf.size());
                t.file->read(reinterpret_cast<char *>(buf.data()), n);
                require(t.file->good(), key);
                f.write(reinterpret_cast<const char *>(buf.data()), n);
                left -= n;
            }
        }
    });
    dense("norm.weight", "output_norm.weight");
    add("rope_freqs.weight", GGML_TYPE_F32, {256}, [](std::ostream & f) {
        std::vector<float> freq(256, 1e30f);
        std::fill_n(freq.begin(), 64, 1.f);
        f.write(reinterpret_cast<const char *>(freq.data()), 256 * sizeof(float));
    });
    const std::pair<string, string> names[] = {
        {"input_layernorm","attn_norm"}, {"post_attention_layernorm","post_attention_norm"},
        {"pre_feedforward_layernorm","ffn_norm"}, {"post_feedforward_layernorm","post_ffw_norm"},
        {"pre_feedforward_layernorm_2","pre_ffw_norm_2"}, {"post_feedforward_layernorm_1","post_ffw_norm_1"},
        {"post_feedforward_layernorm_2","post_ffw_norm_2"}, {"router.proj","ffn_gate_inp"},
        {"self_attn.q_proj","attn_q"}, {"self_attn.k_proj","attn_k"}, {"self_attn.v_proj","attn_v"},
        {"self_attn.o_proj","attn_output"}, {"self_attn.k_norm","attn_k_norm"}, {"self_attn.q_norm","attn_q_norm"},
        {"mlp.gate_proj","ffn_gate"}, {"mlp.up_proj","ffn_up"}, {"mlp.down_proj","ffn_down"},
    };
    for (int i = 0; i < 30; ++i) {
        const string prefix = "layers." + std::to_string(i) + ".";
        const string block = "blk." + std::to_string(i) + ".";
        for (const auto & [key, name] : names) {
            if (name == "attn_v" && h.at("layer_types").at(i) != "sliding_attention") continue;
            dense(prefix + key + ".weight", block + name + ".weight");
        }
        dense(prefix + "layer_scalar", block + "layer_output_scale.weight");
        dense(prefix + "router.scale", block + "ffn_gate_inp.scale");
        dense(prefix + "router.per_expert_scale", block + "ffn_down_exps.scale");
        add(block + "ffn_gate_up_exps.weight", GGML_TYPE_NVFP4_KS, {2816,1408,128},
            [prefix,&src](std::ostream & f) {
                for (int j = 0; j < 128; ++j) {
                    const auto expert = prefix + "experts." + std::to_string(j) + ".";
                    src.projection(f, expert + "gate_proj", 704, 2816);
                    src.projection(f, expert + "up_proj", 704, 2816);
                }
            });
        add(block + "ffn_down_exps.weight", GGML_TYPE_NVFP4_KS, {704,2816,128},
            [prefix,&src](std::ostream & f) {
                for (int j = 0; j < 128; ++j) {
                    src.projection(f, prefix + "experts." + std::to_string(j) + ".down_proj", 2816, 704);
                }
            });
    }
    dense("marker_head.weight", "output.weight");
    bytes header(gguf_get_meta_size(gg.get()));
    gguf_get_meta_data(gg.get(), header.data());
    out.write(reinterpret_cast<const char *>(header.data()), header.size());
    const char pad[32] = {};
    for (const auto & [size, write] : plan) {
        const auto start = out.tellp();
        write(out);
        require(out.good() && (start == std::streampos(-1) || out.tellp() - start == std::streamoff(size)), "Unexpected tensor size or I/O error");
        out.write(pad, (32 - size % 32) % 32);
    }
    out.flush();
    require(out.good(), "Cannot write GGUF");
}

int main(int argc, char ** argv) {
    try {
        require(argc == 2, "Usage: jina-convert OUTPUT.gguf");
        if (string(argv[1]) == "-") {
            convert(std::cout);
            return 0;
        }
        std::ofstream out(argv[1], std::ios::binary);
        require(out.good(), "Cannot open output file");
        convert(out);
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "Conversion failed: " << e.what() << '\n';
        return 1;
    }
}
