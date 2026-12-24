#include "server-decision.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <stdexcept>

static const char * decision_question_type_name(server_decision_question_type type) {
    switch (type) {
        case SERVER_DECISION_QUESTION_CHOICE: return "choice";
        case SERVER_DECISION_QUESTION_SCORE:  return "score";
        case SERVER_DECISION_QUESTION_NOUL:   return "noul";
    }
    return "";
}

// lev reads noul from a rating scale: 0 = certainly no, 8 = certainly yes
static const size_t DECISION_LEV_N_RATINGS = 9;

// Marker order in Jina Decision v1 is choice[255], level[10], yes, no.
static constexpr size_t JINA_CHOICES = 255;
static constexpr size_t JINA_LEVELS  = 10;
static size_t jina_offset(server_decision_question_type t) {
    switch (t) {
        case SERVER_DECISION_QUESTION_CHOICE: return 0;
        case SERVER_DECISION_QUESTION_SCORE:  return JINA_CHOICES;
        case SERVER_DECISION_QUESTION_NOUL:   return JINA_CHOICES + JINA_LEVELS;
    }
    throw std::invalid_argument("invalid Jina question type");
}

static std::string decision_meta_str(const llama_model * model, const std::string & key) {
    char buf[256];
    const int32_t n = llama_model_meta_val_str(model, key.c_str(), buf, sizeof(buf));
    return n < 0 ? "" : std::string(buf);
}

static const std::map<common_decision_type, std::string> COMMON_DECISION_TYPE_NAMES = {
    { COMMON_DECISION_TYPE_JINA,    "jina"    },
    { COMMON_DECISION_TYPE_OPENJEV, "openjev" },
    { COMMON_DECISION_TYPE_LEV,     "lev"     },
    { COMMON_DECISION_TYPE_NIMBLE,  "nimble"  },
};

static common_decision_type common_decision_type_from_string(const std::string & str) {
    for (const auto & pair : COMMON_DECISION_TYPE_NAMES) {
        if (pair.second == str) {
            return pair.first;
        }
    }
    return COMMON_DECISION_TYPE_UNKNOWN;
}

static common_decision_type common_get_decision_type(const struct llama_model * model) {
    char buf[64];
    if (llama_model_meta_val_str(model, "general.architecture", buf, sizeof(buf)) < 0) {
        return COMMON_DECISION_TYPE_NONE;
    }
    const std::string key = std::string(buf) + ".decision.type";
    if (llama_model_meta_val_str(model, key.c_str(), buf, sizeof(buf)) < 0) {
        return COMMON_DECISION_TYPE_NONE;
    }
    return common_decision_type_from_string(buf);
}

//
// model-specific setup
//

void server_decision_context::init(const llama_model * model) {
    *this = server_decision_context();

    const common_decision_type model_type = common_get_decision_type(model);
    if (model_type == COMMON_DECISION_TYPE_NONE) {
        return;
    }

    const std::string prefix    = decision_meta_str(model, "general.architecture") + ".decision.";
    const std::string type_name = decision_meta_str(model, prefix + "type");

    vocab = llama_model_get_vocab(model);

    const char * tmpl_src = llama_model_chat_template(model, "systemone");
    if (tmpl_src == nullptr) {
        throw std::runtime_error("decision model has no \"systemone\" template");
    }
    tmpl = std::make_shared<const common_chat_template>(tmpl_src, "", "");

    const std::string prefix_temp = prefix + "temperature.";
    for (int32_t i = 0; i < llama_model_meta_count(model); i++) {
        char key[256];
        char val[64];
        if (llama_model_meta_key_by_index(model, i, key, sizeof(key)) < 0 || !string_starts_with(key, prefix_temp)) {
            continue;
        }
        if (llama_model_meta_val_str_by_index(model, i, val, sizeof(val)) < 0) {
            continue;
        }
        const float temp = std::strtof(val, nullptr);
        if (temp <= 0.0f) {
            throw std::runtime_error(string_format("invalid decision temperature: %s = %s", key, val));
        }
        temperatures[key + prefix_temp.size()] = temp;
    }

    if (model_type == COMMON_DECISION_TYPE_JINA) {
        if (!temperatures.count("choice") || !std::isfinite(temperatures.at("choice"))) {
            throw std::runtime_error("missing or invalid Jina choice temperature");
        }
        // Original choice-only GGUF files still contain all marker weights.
        // Missing temperatures can be supplied from the checkpoint's decision_config.json.
        if (const char * path = std::getenv("JINA_DECISION_CONFIG")) {
            std::ifstream input(path);
            if (!input) throw std::runtime_error("cannot open JINA_DECISION_CONFIG");
            const auto cfg = json::parse(input).at("temperatures");
            for (const char * key : {"choice", "score", "noul"}) {
                const float v = cfg.at(key).get<float>();
                if (!std::isfinite(v) || v <= 0 ||
                    (temperatures.count(key) && std::abs(temperatures.at(key) - v) > 1e-6f)) {
                    throw std::runtime_error(std::string("invalid or conflicting Jina temperature: ") + key);
                }
                temperatures.emplace(key, v);
            }
        }
        auto add_marker = [&](const std::string & marker) {
            const auto ids = common_tokenize(vocab, marker, false, true);
            if (ids.size() != 1 || ids.front() != 262144 + (int) labels.size()) {
                throw std::runtime_error("invalid Jina marker: " + marker);
            }
            labels.push_back(ids.front());
            label_texts.push_back(marker);
        };
        for (int i = 0; i < (int) JINA_CHOICES; ++i) add_marker(string_format("<|choice_%d|>", i));
        for (int i = 0; i < (int) JINA_LEVELS; ++i) add_marker(string_format("<|level_%d|>", i));
        add_marker("<|yes|>");
        add_marker("<|no|>");
        n_options_max = JINA_CHOICES;
        noul_true_first = true;
    } else if (model_type == COMMON_DECISION_TYPE_OPENJEV) {
        // one letter per option, each must be a single token
        const std::string letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
        for (const char c : letters) {
            const auto toks = common_tokenize(vocab, std::string(1, c), false, false);
            if (toks.size() != 1) {
                throw std::runtime_error(string_format("decision label '%c' is not a single token", c));
            }
            labels.push_back(toks[0]);
        }
        n_options_max   = labels.size();
        noul_true_first = true;
    } else if (model_type == COMMON_DECISION_TYPE_LEV || model_type == COMMON_DECISION_TYPE_NIMBLE) {
        // label codes are A..Z then AA..ZZ, only the ones that are a single token are used
        std::vector<std::string> codes;
        for (char a = 'A'; a <= 'Z'; a++) {
            codes.push_back(std::string(1, a));
        }
        for (char a = 'A'; a <= 'Z'; a++) {
            for (char b = 'A'; b <= 'Z'; b++) {
                codes.push_back(std::string{a, b});
            }
        }
        for (const auto & code : codes) {
            const auto toks = common_tokenize(vocab, code, false, false);
            if (toks.size() == 1 && labels.size() < 255) {
                labels.push_back(toks[0]);
                label_texts.push_back(code);
            }
        }
        n_options_max = labels.size();
    } else {
        throw std::runtime_error("unsupported decision model type: " + type_name);
    }
    type = model_type;

    SRV_INF("decision model type: %s\n", type_name.c_str());
}

//
// request parsing
//

std::vector<server_decision_question> server_decision_context::parse_questions(const json & body) const {
    if (!body.contains("state") || body.at("state").is_null()) {
        throw std::invalid_argument("\"state\" must be provided");
    }
    if (!body.contains("questions") || !body.at("questions").is_object() || body.at("questions").empty()) {
        throw std::invalid_argument("\"questions\" must be a non-empty object");
    }

    const bool jina = type == COMMON_DECISION_TYPE_JINA;
    const auto content = [](const json & v) {
        return v.is_string() || v.is_object() || v.is_array();
    };
    if (jina && body.contains("stream") && body.at("stream") != false) {
        throw std::invalid_argument("streaming is not supported");
    }
    if (jina && !content(body.at("state"))) {
        throw std::invalid_argument("Jina state must be a string, object or array");
    }
    if (jina && body.at("questions").size() > 128) {
        throw std::invalid_argument("Jina accepts up to 128 questions per request");
    }
    std::vector<server_decision_question> questions;
    for (const auto & [id, q] : body.at("questions").items()) {
        auto err = [&id = id](const std::string & msg) {
            return std::invalid_argument("questions." + id + ": " + msg);
        };
        if (!q.is_object()) {
            throw err("must be an object");
        }
        if (jina && q.contains("multiple") && q.at("multiple") != false) {
            throw err("Jina does not support multiple selections");
        }
        if (!jina && (!q.contains("instructions") || q.at("instructions").is_null())) {
            throw err("\"instructions\" must be provided");
        }

        server_decision_question question;
        question.id           = id;
        question.instructions = q.contains("instructions") ? q.at("instructions") : json();
        if (jina && !question.instructions.is_null() && !content(question.instructions)) {
            throw err("instructions must be text, an object, an array or null");
        }
        if (!q.contains("type") || !q.at("type").is_string()) {
            throw err("type must be a string");
        }

        const std::string type_name = json_value(q, "type", std::string());
        const json        criteria  = q.contains("criteria") ? q.at("criteria") : json();

        if (type_name == "choice") {
            question.type = SERVER_DECISION_QUESTION_CHOICE;
            if (!criteria.is_object() || criteria.empty()) {
                throw err("\"criteria\" must be a non-empty object");
            }
            for (const auto & [key, description] : criteria.items()) {
                if (jina && !description.is_null() && !content(description)) {
                    throw err("choice descriptions must be text, objects, arrays or null");
                }
                question.options.push_back({key, jina && description.is_null() ? json(key) : description});
            }
        } else if (type_name == "score") {
            question.type = SERVER_DECISION_QUESTION_SCORE;
            if (!criteria.is_array() || criteria.size() < 2 || criteria.size() > 10) {
                throw err("\"criteria\" must be an array of 2 to 10 levels");
            }
            for (size_t i = 0; i < criteria.size(); i++) {
                if (jina && !content(criteria.at(i))) {
                    throw err("score levels must be text, objects or arrays");
                }
                question.options.push_back({std::to_string(i), criteria.at(i)});
            }
        } else if (type_name == "noul") {
            question.type = SERVER_DECISION_QUESTION_NOUL;
            if (!criteria.is_null() && !criteria.is_object()) {
                throw err("\"criteria\" must be an object");
            }
            if (jina && criteria.is_object()) {
                for (const auto & [key, description] : criteria.items()) {
                    if (key != "false" && key != "true") {
                        throw err("noul criteria may only specify true and false");
                    }
                    if (!description.is_null() && !content(description)) {
                        throw err("noul descriptions must be text, objects, arrays or null");
                    }
                }
            }
            for (const char * key : {"false", "true"}) {
                question.options.push_back({key, criteria.is_object() && criteria.contains(key) ? criteria.at(key) : json()});
            }
            if (noul_true_first) {
                std::swap(question.options[0], question.options[1]);
            }
        } else {
            throw err("\"type\" must be one of: choice, score, noul");
        }

        if (type == COMMON_DECISION_TYPE_JINA) {
            if (question.type == SERVER_DECISION_QUESTION_CHOICE && question.options.size() < 2) {
                throw err("Jina requires at least two options for choice");
            }
            const auto it = temperatures.find(type_name);
            if (it == temperatures.end() || !std::isfinite(it->second) || it->second <= 0) {
                throw err("missing Jina temperature for " + type_name + ", supply JINA_DECISION_CONFIG");
            }
        }
        if (question.options.size() > n_options_max) {
            throw err(string_format("too many options (%zu), this model supports at most %zu", question.options.size(), n_options_max));
        }

        questions.push_back(std::move(question));
    }
    return questions;
}

//
// images
//

static const size_t DECISION_MAX_IMAGES = 8;

static void decision_count_image(const json & url, size_t & n_images) {
    if (!url.is_string() || !string_starts_with(url.get<std::string>(), "data:image/")) {
        throw std::invalid_argument("images must be data URLs (data:image/...;base64,...)");
    }
    if (n_images >= DECISION_MAX_IMAGES) {
        throw std::invalid_argument(string_format("too many images, the maximum is %zu", DECISION_MAX_IMAGES));
    }
    n_images++;
}

size_t server_decision_context::count_images(const json & body) const {
    size_t n_images = 0;
    if (body.contains("images") && !body.at("images").is_null()) {
        if (!body.at("images").is_array()) {
            throw std::invalid_argument("\"images\" must be an array");
        }
        for (const auto & url : body.at("images")) {
            decision_count_image(url, n_images);
        }
    }

    const json & state = body.at("state");
    const bool is_wrapped = state.is_object() && state.contains("messages");
    const json & messages = is_wrapped ? state.at("messages") : state;
    if (!messages.is_array()) {
        return n_images;
    }

    // chat messages: the image parts of the content
    for (const auto & msg : messages) {
        if (!msg.is_object() || !msg.contains("content") || !msg.at("content").is_array()) {
            continue;
        }
        for (const auto & part : msg.at("content")) {
            if (part.is_object() && json_value(part, "type", std::string()) == "image_url" && part.contains("image_url")) {
                const json & image_url = part.at("image_url");
                decision_count_image(image_url.is_object() && image_url.contains("url") ? image_url.at("url") : image_url, n_images);
            }
        }
    }
    return n_images;
}

//
// prompt
//

// sort the keys of all objects of a JSON value
static json decision_sort_keys(const json & val) {
    if (val.is_array()) {
        json out = json::array();
        for (const auto & item : val) {
            out.push_back(decision_sort_keys(item));
        }
        return out;
    }
    if (val.is_object()) {
        std::map<std::string, json> sorted;
        for (const auto & [key, item] : val.items()) {
            sorted[key] = decision_sort_keys(item);
        }
        json out = json::object();
        for (const auto & [key, item] : sorted) {
            out[key] = item;
        }
        return out;
    }
    return val;
}

size_t server_decision_context::n_variants(const server_decision_question & question) const {
    // lev shows the options of a choice in 2 orders, to cancel the preference for the first label
    if (type == COMMON_DECISION_TYPE_LEV && question.type == SERVER_DECISION_QUESTION_CHOICE && question.options.size() > 1) {
        return 2;
    }
    return 1;
}

size_t server_decision_context::n_outputs(const server_decision_question & question) const {
    if (type == COMMON_DECISION_TYPE_LEV && question.type == SERVER_DECISION_QUESTION_NOUL) {
        return DECISION_LEV_N_RATINGS;
    }
    return question.options.size();
}

json server_decision_context::render_options(const server_decision_question & question, size_t variant) const {
    const size_t n_options = question.options.size();

    // the second variant shows the options in the reverse order
    json options = json::array();
    for (size_t i = 0; i < n_options; i++) {
        const auto & opt = question.options[variant == 0 ? i : n_options - 1 - i];
        json option = json{
            {"key",         opt.key},
            {"description", opt.description},
        };
        if (!label_texts.empty()) {
            option["label"] = label_texts[i];
        }
        options.push_back(option);
    }
    return options;
}

// Jina AI modeling.py (CC BY-NC 4.0). Preserve JSON order and escape marker
// spellings supplied by the caller before inserting our own decision tokens.
static std::string jina_text(const json & value) {
    std::string s = value.is_string() ? value.get<std::string>() : value.dump();
    size_t pos = 0;
    while ((pos = s.find("<|", pos)) != std::string::npos) {
        if (s.compare(pos, 9, "<|choice_") == 0 || s.compare(pos, 8, "<|level_") == 0 ||
            s.compare(pos, 7, "<|yes|>") == 0 || s.compare(pos, 6, "<|no|>") == 0) {
            s.insert(pos + 1, "\\");
        }
        pos += 2;
    }
    return s;
}

static std::string jina_key(const std::string & key) {
    std::string escaped = jina_text(key);
    string_replace_all(escaped, "&", "&amp;");
    string_replace_all(escaped, "<", "&lt;");
    string_replace_all(escaped, ">", "&gt;");
    string_replace_all(escaped, "\"", "&quot;");
    return escaped;
}

std::string server_decision_context::render(
        const json & state,
        const std::vector<server_decision_question> & questions,
        const server_decision_question & question,
        size_t variant) const {
    // the template is given raw JSON values, it serializes the ones that are not strings
    json inp = json{
        {"id",           question.id},
        {"type",         decision_question_type_name(question.type)},
        {"instructions", question.instructions},
        {"state",        state},
        {"options",      type == COMMON_DECISION_TYPE_JINA ? json() : render_options(question, variant)},
    };

    if (type == COMMON_DECISION_TYPE_JINA) {
        std::string blocks;
        for (size_t i = 0; i < question.options.size(); ++i) {
            const auto & opt = question.options[i];
            const auto & marker = label_texts[jina_offset(question.type) + i];
            const auto text = jina_text(opt.description);
            if (question.type == SERVER_DECISION_QUESTION_CHOICE) {
                blocks += "<choice key=\"" + jina_key(opt.key) + "\">\n" + marker + "\n" + text + "\n</choice>\n";
            } else if (question.type == SERVER_DECISION_QUESTION_SCORE) {
                blocks += "<level index=\"" + std::to_string(i) + "\">\n" + marker + "\n" + text + "\n</level>\n";
            } else if (opt.description.is_null()) {
                blocks += marker + "\n";
            } else {
                const std::string tag = opt.key == "true" ? "yes" : "no";
                blocks += "<" + tag + ">\n" + marker + "\n" + text + "\n</" + tag + ">\n";
            }
        }
        inp["state"] = jina_text(state);
        inp["instructions"] = jina_text(question.instructions);
        inp["options"] = blocks;
    }

    // the nimble prompt lists all the questions of the request
    if (type == COMMON_DECISION_TYPE_NIMBLE) {
        inp["questions"] = json::array();
        for (const auto & q : questions) {
            inp["questions"].push_back(json{
                {"id",           q.id},
                {"type",         decision_question_type_name(q.type)},
                {"instructions", q.instructions},
                {"options",      render_options(q, 0)},
            });
        }
    }

    // lev was trained with sorted keys
    if (type == COMMON_DECISION_TYPE_LEV) {
        inp = decision_sort_keys(inp);
    }

    // no image input
    inp["images"] = json::array();

    jinja::context ctx(tmpl->source());
    jinja::global_from_json(ctx, inp, false);
    jinja::runtime runtime(ctx);
    const jinja::value results = runtime.execute(tmpl->prog);
    return jinja::runtime::gather_string_parts(results)->as_string().str();
}

void server_decision_context::fill_task(
        const json & state,
        const std::vector<server_decision_question> & questions,
        const server_decision_question & question,
        size_t variant,
        server_task & task) const {
    const std::string prompt = render(state, questions, question, variant);

    // lev reads the ratings of a noul question at its first labels, not at the digits
    const size_t offset = type == COMMON_DECISION_TYPE_JINA ? jina_offset(question.type) : 0;
    task.decision.labels.assign(labels.begin() + offset, labels.begin() + offset + n_outputs(question));
    const auto ids = common_tokenize(vocab, prompt, false, true);
    if (type == COMMON_DECISION_TYPE_JINA) {
        // Reusing a different prefix changes quantized batch boundaries and
        // can shift scores. Recompute the entire prompt for each decision.
        task.data["cache_prompt"] = false;
        size_t next = 0;
        for (const auto id : ids) {
            if (id >= labels.front() && (next == task.decision.labels.size() || id != task.decision.labels[next++])) {
                throw std::invalid_argument("unexpected Jina marker in prompt");
            }
        }
        if (next != task.decision.labels.size()) {
            throw std::invalid_argument("missing Jina markers in prompt");
        }
    }
    task.tokens = server_tokens(ids, false);
}

//
// answer
//

float server_decision_context::get_temperature(const server_decision_question & question) const {
    const size_t n = question.options.size();
    const std::string type_name = decision_question_type_name(question.type);

    // the temperature can depend on the number of options, the buckets are the ones used to fit it
    std::string bucket;
    if (type == COMMON_DECISION_TYPE_LEV) {
        bucket = n <= 8 ? "small" : n <= 26 ? "mid" : "large";
    } else {
        bucket = n <= 2 ? "2" : n <= 5 ? "3_5" : n <= 10 ? "6_10" : "11";
    }

    for (const auto & name : {type_name + "." + bucket, type_name}) {
        const auto it = temperatures.find(name);
        if (it != temperatures.end()) {
            return it->second;
        }
    }
    return 1.0f;
}

// confidence formulas are the ones published by TypeSafe

static double decision_confidence_choice(const std::vector<double> & probs) {
    if (probs.size() < 2) {
        return 1.0;
    }
    const double uniform = 1.0 / probs.size();
    const double p_max   = *std::max_element(probs.begin(), probs.end());
    return std::max(0.0, (p_max - uniform) / (1.0 - uniform));
}

static double decision_confidence_score(const std::vector<double> & probs) {
    if (probs.size() < 2) {
        return 1.0;
    }
    const size_t n    = probs.size();
    const size_t mode = std::max_element(probs.begin(), probs.end()) - probs.begin();

    // mean distance to the mode, relative to the one of a uniform distribution around its center
    double dist         = 0.0;
    double dist_uniform = 0.0;
    for (size_t i = 0; i < n; i++) {
        dist         += probs[i] * std::fabs((double) i - (double) mode);
        dist_uniform += std::fabs((double) i - (n - 1) / 2.0) / n;
    }
    return std::max(0.0, 1.0 - dist / dist_uniform);
}

json server_decision_context::format_answer(const server_decision_question & question, const std::vector<std::vector<float>> & scores) const {
    const size_t n = n_outputs(question);
    if (scores.size() != n_variants(question)) {
        throw std::runtime_error("decision result does not match the number of variants");
    }

    // softmax over the outputs of each variant, then the average of the variants
    const float temperature = get_temperature(question);
    std::vector<double> probs(n, 0.0);
    for (size_t v = 0; v < scores.size(); v++) {
        const auto & s = scores[v];
        if (s.size() != n) {
            throw std::runtime_error("decision result does not match the number of options");
        }
        const float score_max = *std::max_element(s.begin(), s.end());
        std::vector<double> p(n);
        double sum = 0.0;
        for (size_t i = 0; i < n; i++) {
            p[i] = std::exp((double) (s[i] - score_max) / temperature);
            sum += p[i];
        }
        for (size_t i = 0; i < n; i++) {
            // the second variant is in the reverse order
            probs[v == 0 ? i : n - 1 - i] += p[i] / sum / scores.size();
        }
    }

    json answer = json{{"type", decision_question_type_name(question.type)}};

    if (question.type == SERVER_DECISION_QUESTION_NOUL) {
        if (type == COMMON_DECISION_TYPE_LEV) {
            double expected = 0.0;
            for (size_t i = 0; i < n; i++) {
                expected += probs[i] * i / (n - 1);
            }
            answer["noul"] = expected;
            return answer;
        }
        for (size_t i = 0; i < n; i++) {
            if (question.options[i].key == "true") {
                answer["noul"] = probs[i];
            }
        }
        return answer;
    }

    json probabilities = json::object();
    for (size_t i = 0; i < n; i++) {
        probabilities[question.options[i].key] = probs[i];
    }

    if (question.type == SERVER_DECISION_QUESTION_CHOICE) {
        const size_t best = std::max_element(probs.begin(), probs.end()) - probs.begin();
        answer["choice"]        = question.options[best].key;
        answer["probabilities"] = probabilities;
        answer["confidence"]    = decision_confidence_choice(probs);
    } else {
        double expected = 0.0;
        json legend = json::object();
        for (size_t i = 0; i < n; i++) {
            expected += i * probs[i];
            legend[question.options[i].key] = question.options[i].description;
        }
        answer["score"]         = expected;
        answer["legend"]        = legend;
        answer["probabilities"] = probabilities;
        answer["confidence"]    = decision_confidence_score(probs);
    }
    return answer;
}
