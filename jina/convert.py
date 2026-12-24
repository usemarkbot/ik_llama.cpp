"""Jina Decision v1 text tower, ModelOpt NVFP4 to ik_llama NVFP4_KS."""
import sys,json,struct,hashlib,os
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'gguf-py'))
import gguf
Q=gguf.GGMLQuantizationType
root=Path('weights')
h=json.loads((root/'config.json').read_text())['text_config']
assert (h['num_hidden_layers'],h['hidden_size'],h['num_experts'],h['top_k_experts'],h['moe_intermediate_size'])==(30,2816,128,8,704)
preview=sys.argv[1:]==['--layout']
if not preview:
    for row in (root/'sums').read_text().splitlines():
        digest,name=row.split()
        with (root/name).open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=digest:raise ValueError(name)
t={}
for f in root.glob('*.safetensors'):
    with f.open('rb') as fp:
        length=struct.unpack('<Q',fp.read(8))[0]
        meta=json.loads(fp.read(length))
    for k,v in meta.items():
        if k.startswith('model.language_model.') or k=='marker_head.weight':
            t[k.removeprefix('model.language_model.')]=(f,8+length+v['data_offsets'][0],v['shape'],v['dtype'])
def data(k):
    f,pos,shape,dt=t[k]
    return np.memmap(f,mode='r',offset=pos,shape=tuple(shape),dtype={'U8':'u1','F8_E4M3':'u1','BF16':'<u2','F32':'<f4'}[dt])
def fp(k):
    a=data(k)
    return (a.astype('<u4')<<16).view('<f4') if t[k][3]=='BF16' else a
def pack(base,out):
    codes=data(base+'.weight')
    scales=data(base+'.weight_scale')
    outer=data(base+'.weight_scale_2')
    rows,n=scales.shape
    assert codes.shape==(rows,n*8) and n%4==0 and np.isfinite(outer) and outer>0
    assert not (scales>=127).any()
    out[:,:4]=np.asarray(outer).reshape(1).view('u1')
    b=out[:,4:].reshape(rows,n//4,36)
    b[:,:,:4]=scales.reshape(rows,n//4,4)
    a=codes.reshape(rows,n//4,4,8)
    dst=b[:,:,4:].reshape(rows,n//4,4,8)
    lo,hi=a[:,:,:,:4],a[:,:,:,4:]
    dst[:,:,:,0::2]=(lo&15)|(hi<<4)
    dst[:,:,:,1::2]=(lo>>4)|(hi&240)
    if base.endswith('.0.gate_proj'):
        assert np.array_equal(lo,(dst[...,::2]&15)|(dst[...,1::2]<<4))
        assert np.array_equal(hi,(dst[...,::2]>>4)|(dst[...,1::2]&240))
def experts(p,parts,shape):
    out=np.empty(shape,np.uint8)
    for i,buf in enumerate(out):
        for part,view in zip(parts,np.split(buf,len(parts))):
            pack(f'{p}experts.{i}.{part}_proj',view)
    return out
out=Path('layout.gguf' if preview else 'jina.gguf.tmp')
w=gguf.GGUFWriter(out,'gemma4')
w.add_name('Jina Decision v1 NVFP4 text')
w.add_file_type(gguf.LlamaFileType.MOSTLY_NVFP4_KS)
w.add_context_length(h['max_position_embeddings'])
w.add_embedding_length(2816)
w.add_block_count(30)
w.add_head_count(16)
w.add_layer_norm_rms_eps(h['rms_norm_eps'])
w.add_feed_forward_length(2112)
w.add_expert_count(128)
w.add_expert_used_count(8)
w.add_expert_feed_forward_length(704)
w.add_embedding_length_per_layer_input(0)
swa=[v=='sliding_attention' for v in h['layer_types']]
w.add_head_count_kv([8 if s else 2 for s in swa])
w.add_sliding_window(h['sliding_window'])
w.add_sliding_window_pattern(swa)
w.add_shared_kv_layers(0)
w.add_key_length(512)
w.add_value_length(512)
for k in ['key','value']:w.add_uint32('gemma4.attention.'+k+'_length_swa',256)
w.add_rope_dimension_count(512)
w.add_rope_dimension_count_swa(256)
w.add_rope_freq_base(1000000.0)
w.add_rope_freq_base_swa(10000.0)
w.add_final_logit_softcapping(0.)
tok=json.loads((root/'tokenizer.json').read_text())
vocab=tok['model']['vocab']
tokens=['']*262411
types=[1]*len(tokens)
for v,i in vocab.items():tokens[i]=v
for item in tok['added_tokens']:
    i=item['id']; tokens[i]=item['content'];types[i]=3 if item['special'] else 4
types[3]=2
assert all(tokens) and tokens[262144]=='<|choice_0|>' and tokens[-1]=='<|no|>'
w.add_tokenizer_model('gemma4')
w.add_token_list(tokens)
w.add_token_scores([0.]*len(tokens))
w.add_token_types(types)
w.add_token_merges([' '.join(m) if isinstance(m,list) else m for m in tok['model']['merges']])
w.add_bos_token_id(2);w.add_eos_token_id(1);w.add_unk_token_id(3);w.add_pad_token_id(0)
w.add_add_bos_token(True);w.add_add_space_prefix(False)
items=[]
def add(name,shape,dtype,fn,raw=None):
    dt=np.dtype(dtype)
    w.add_tensor_info(name,shape,dt,int(np.prod(shape))*dt.itemsize,raw_dtype=raw)
    items.append((name,shape,dt,fn))
def dense(k,name):
    shape=t[k][2]
    if len(shape)==1 or 'router' in k:
        add(name,shape,'<f4',lambda:fp(k))
    else:
        assert t[k][3]=='BF16'
        add(name,shape,'<u2',lambda:data(k),Q.BF16)
add('token_embd.weight',[262411,2816],'<u2',lambda:np.concatenate([data('embed_tokens.weight'),data('embed_tokens.fusion_embedding.weight')]),Q.BF16)
dense('norm.weight','output_norm.weight')
add('rope_freqs.weight',[256],'<f4',lambda:np.array([1.]*64+[1e30]*192,dtype='<f4'))
names={'input_layernorm':'attn_norm','post_attention_layernorm':'post_attention_norm','pre_feedforward_layernorm':'ffn_norm','post_feedforward_layernorm':'post_ffw_norm','pre_feedforward_layernorm_2':'pre_ffw_norm_2','post_feedforward_layernorm_1':'post_ffw_norm_1','post_feedforward_layernorm_2':'post_ffw_norm_2','router.proj':'ffn_gate_inp'}
for a,b in [('q_proj','q'),('k_proj','k'),('v_proj','v'),('o_proj','output'),('k_norm','k_norm'),('q_norm','q_norm')]:names['self_attn.'+a]='attn_'+b
for a in ['gate','up','down']:names['mlp.'+a+'_proj']='ffn_'+a
for i in range(30):
    p=f'layers.{i}.'
    b=f'blk.{i}.'
    for k,name in names.items():
        if k=='self_attn.v_proj' and not swa[i]:continue
        dense(p+k+'.weight',b+name+'.weight')
    dense(p+'layer_scalar',b+'layer_output_scale.weight')
    dense(p+'router.scale',b+'ffn_gate_inp.scale')
    dense(p+'router.per_expert_scale',b+'ffn_down_exps.scale')
    for key,parts,rows,cols in [('gate_up',['gate','up'],1408,2816),('down',['down'],2816,704)]:
        shape=(128,rows,4+cols//64*36)
        add(b+'ffn_'+key+'_exps.weight',shape,'u1',lambda p=p,parts=parts,shape=shape:experts(p,parts,shape),Q.NVFP4_KS)
print(len(items),sum(int(np.prod(s))*d.itemsize for _,s,d,_ in items),flush=True)
w.write_header_to_file();w.write_kv_data_to_file();w.write_ti_data_to_file()
if preview:
    # Metadata-only sparse file for validating tensor dimensions. Never serve it.
    f=w.fout[0]
    f.truncate(((f.tell()+31)//32)*32+sum(((int(np.prod(s))*d.itemsize+31)//32)*32 for _,s,d,_ in items))
else:
    for name,shape,dt,fn in items:
        a=fn()
        assert a.dtype==dt and list(a.shape)==list(shape),name
        w.write_tensor_data(a)
        if 'down_exps.weight' in name:print(name,flush=True)
        del a
    np.save('marker_head.npy',fp('marker_head.weight'))
w.close()
if not preview:os.replace(out,'jina.gguf')
