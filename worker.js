importScripts('ort/ort.wasm.min.js');
const PARTS=5,TOTAL=89465301,N=273,CACHE='waink-model-1';
ort.env.wasm.numThreads=1;ort.env.wasm.wasmPaths=new URL('ort/',location.href).href;
let S=null,E=null,ready=null,job=Promise.resolve();
async function get(u,on){let c=null;try{c=await caches.open(CACHE)}catch{}
 const h=await c?.match(u);if(h){const b=new Uint8Array(await h.arrayBuffer());on(b.length);return b}
 const r=await fetch(u);if(!r.ok)throw 0;const a=[];let n=0;
 if(r.body){const d=r.body.getReader();for(;;){const{done,value}=await d.read();if(done)break;a.push(value);n+=value.length;on(value.length)}}else{const b=new Uint8Array(await r.arrayBuffer());a.push(b);n=b.length;on(n)}
 const b=new Uint8Array(n);let o=0;for(const v of a){b.set(v,o);o+=v.length}
 try{await c?.put(u,new Response(b))}catch{}return b}
async function load(){let got=0,last=0;const m=new Uint8Array(TOTAL);let o=0;
 const on=n=>{got+=n;if(got-last>5e5){last=got;postMessage({prog:Math.min(.97,got/TOTAL*.97)})}};
 for(let i=0;i<PARTS;i++){const b=await get('model/m'+i,on);m.set(b,o);o+=b.length}if(o!=TOTAL){try{await caches.delete(CACHE)}catch{}throw 0}
 const e=await get('model/e.bin',()=>{});E=new Float32Array(e.buffer);
 S=await ort.InferenceSession.create(m,{executionProviders:['wasm']});postMessage({prog:1})}
const boot=()=>ready??=load().catch(e=>{ready=null;throw e});
boot().catch(()=>{});
const emb=async x=>(await S.run({x:new ort.Tensor('float32',x,[1,3,224,224])})).y.data;
const soft=v=>{let n=0;for(const k of v)n+=k*k;n=Math.sqrt(n);const p=new Float32Array(N);let mx=-1e9,s=0;for(let i=0;i<N;i++){let d=0;for(let j=0;j<512;j++)d+=E[i*512+j]*v[j];p[i]=100*d/n;if(p[i]>mx)mx=p[i]}for(let i=0;i<N;i++)s+=p[i]=Math.exp(p[i]-mx);for(let i=0;i<N;i++)p[i]/=s;return p};
onmessage=({data})=>{job=job.then(async()=>{try{await boot()}catch{return postMessage({err:'load'})}
 try{const a=Float32Array.from(await emb(data.a));let p=soft(a);if(Math.max(...p)<.8){const b=await emb(data.b);for(let i=0;i<512;i++)a[i]+=b[i];p=soft(a)}postMessage({p,id:data.id})}catch(e){postMessage({err:'run'})}})};
