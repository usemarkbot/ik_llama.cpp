"""One choice per request, no text generation or concurrent model access."""
import ctypes as C,json,sys,time,os
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import threading
worker=threading.Lock()
from types import SimpleNamespace
import numpy as np
from tokenizers import Tokenizer
from prompt import _SYSTEM,_user_turn,MARKER_TOKENS
MODEL='jina-decision-v1-nvfp4-ik'
tok=Tokenizer.from_file('weights/tokenizer.json')
if hasattr(tok,"compile"):tok=tok.compile()
for i,s in enumerate(MARKER_TOKENS):
    assert tok.token_to_id(s)==262144+i
temperature=json.loads(Path('weights/decision_config.json').read_text())['temperatures']['choice']
assert 0 < temperature < 2
def encode(state,q):
    opts=q['criteria']
    if q.get('type')!='choice' or not isinstance(opts,dict) or not 2<=len(opts)<=255:raise ValueError()
    question=SimpleNamespace(type='choice',instructions=q['instructions'],options=list(opts),descriptions=list(opts.values()))
    user=_user_turn(state,question)
    prompt=f'<bos><|turn>system\n{_SYSTEM}<turn|>\n<|turn>user\n{user}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>'
    ids=np.asarray(tok.encode(prompt,add_special_tokens=False).ids,dtype=np.int32)
    if len(ids)>4096 or list(ids[ids>=262144])!=list(range(262144,262144+len(opts))):raise ValueError()
    return ids
def decide(req):
    [(name,q)]=req['questions'].items()
    opts=list(q['criteria'])
    ids=encode(req['state'],q)
    row=np.empty(2816,np.float32)
    if lib.jina_hidden(ids.ctypes.data,len(ids),row.ctypes.data):raise RuntimeError('decode')
    scores=(head[:len(opts)]@row).astype(np.float64)/temperature
    if not np.all(np.isfinite(scores)) or not np.any(row):raise RuntimeError('nonfinite or empty')
    prob=np.exp(scores-scores.max())
    prob/=prob.sum()
    best=int(prob.argmax())
    ans=dict(type='choice',choice=opts[best],confidence=float(prob[best]),probabilities=dict(zip(opts,prob.tolist())))
    return dict(model=MODEL,answers={name:ans},usage=dict(input_tokens=len(ids),output_tokens=0))
class Handler(BaseHTTPRequestHandler):
    def log_message(self,*a):pass
    def reply(self,status,data):
        body=json.dumps(data,allow_nan=False).encode()
        self.send_response(status)
        self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(body)))
        self.end_headers()
        try:self.wfile.write(body)
        except (BrokenPipeError,ConnectionResetError):pass
    def do_GET(self):
        if self.path=='/health':self.reply(200,dict(model=MODEL,status='loaded'))
        else:self.reply(404,{})
    def do_POST(self):
        if self.path!='/v1/systemone':return self.reply(404,{})
        start=time.monotonic()
        try:
            n=int(self.headers.get('Content-Length',0))
            if n<=0 or n>131072:raise ValueError()
            req=json.loads(self.rfile.read(n))
            if not worker.acquire(timeout=90):return self.reply(503,{'error':'worker busy'})
            try:result=decide(req)
            finally:worker.release()
        except (ValueError,TypeError,KeyError,AttributeError):return self.reply(400,{'error':'expected one choice within 4096 tokens'})
        except RuntimeError:return self.reply(503,{'error':'decode failed'})
        print('choice',result['usage']['input_tokens'],round(time.monotonic()-start,2),flush=True)
        self.reply(200,result)
    def setup(self):
        super().setup()
        self.connection.settimeout(15)
if __name__=='__main__':
    lib=C.CDLL(str(Path(__file__).resolve().with_name('libjina.so')))
    lib.jina_open.argtypes=[C.c_char_p,C.c_int]
    lib.jina_hidden.argtypes=[C.c_void_p,C.c_int,C.c_void_p]
    if sys.argv[1:]==['--layout']:
        assert lib.jina_open(b'layout.gguf',4)==0
        print('layout only, no inference')
        sys.exit(0)
    head=np.load('marker_head.npy',allow_pickle=False)
    assert head.shape==(267,2816) and np.isfinite(head).all()
    if lib.jina_open(b'jina.gguf',int(os.getenv('JINA_THREADS','12'))):raise RuntimeError('model load')
    ThreadingHTTPServer(('127.0.0.1',8098),Handler).serve_forever()
