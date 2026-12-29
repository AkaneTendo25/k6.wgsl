import { createServer } from 'node:http';
import { createReadStream, promises as fs } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const mime = new Map(Object.entries({
  '.js': 'text/javascript', '.mjs': 'text/javascript', '.wgsl': 'text/plain',
  '.html': 'text/html', '.css': 'text/css', '.json': 'application/json',
  '.bin': 'application/octet-stream',
}));

function forbidden(name) {
  return name === '..' || /^(?:\.private|\.git)[. ]*$/i.test(name)
    || /[:\\\0]/.test(name) || /[. ]$/.test(name);
}

async function catalog(root) {
  const files=[], checkpoints=[], taehv=[], lora=[];
  async function visit(dir,prefix) {
    for(const entry of await fs.readdir(dir,{withFileTypes:true})) {
      if(forbidden(entry.name)||entry.isSymbolicLink()) continue;
      const name=prefix+entry.name, file=path.join(dir,entry.name);
      if(entry.isDirectory()) {
        if(entry.name==='transformer') checkpoints.push(prefix.slice(0,-1));
        await visit(file,name+'/');
      } else if(entry.isFile() && /\.(json|safetensors)$/i.test(name)) {
        const {size,mtimeMs}=await fs.stat(file);
        const item={path:name,url:'/weights/'+name.split('/').map(encodeURIComponent).join('/'),
          size,lastModified:Math.floor(mtimeMs)};
        files.push(item);
        if(/\.safetensors$/i.test(name)) {
          if(/taehv/i.test(entry.name)) taehv.push(item);
          if(/lora/i.test(name)) lora.push(item);
        }
      }
    }
  }
  await visit(root,'');
  return {files,checkpoints,taehv,lora};
}

function streamWeight(file,size,req,res) {
  const range=req.headers.range;
  let start=0,end=size-1;
  res.setHeader('Accept-Ranges','bytes');
  res.setHeader('Cache-Control','no-store');
  if(range!==undefined) {
    const m=/^bytes=(\d*)-(\d*)$/.exec(range);
    if(m?.[1]) {
      start=Number(m[1]);
      if(m[2]) end=Math.min(end,Number(m[2]));
    } else if(m?.[2]) start=Math.max(0,size-Number(m[2]));
    else start=size;
    if(start>end) return res.writeHead(416,{'Content-Range':'bytes */'+size}).end();
    res.setHeader('Content-Range','bytes '+start+'-'+end+'/'+size);
  }
  res.writeHead(range?206:200,{'Content-Length':end-start+1,'Content-Type':'application/octet-stream',
    'X-Content-Type-Options':'nosniff'});
  if(req.method==='HEAD'||!size) return res.end();
  const length=end-start+1;
  const stream=createReadStream(file,{start,end,highWaterMark:length>=(4<<20)?(4<<20):(1<<20)});
  res.once('close',()=>stream.destroy());
  // A replaced/truncated file must not leave the browser waiting for
  // the remainder of an advertised byte range on a keep-alive socket.
  stream.once('end',()=>{ if(stream.bytesRead!==length) res.destroy(); });
  stream.on('error',()=>res.destroy()).pipe(res);
}

async function serve(root, weights, req, res) {
  const end = status => res.writeHead(status).end();
  if (!['GET', 'HEAD'].includes(req.method)) return end(405);
  let name;
  try {
    name = decodeURIComponent(req.url.split(/[?#]/, 1)[0]);
  } catch {
    return end(404);
  }
  if (!name.startsWith('/') || name.startsWith('//')) return end(403);
  const remote=name.startsWith('/weights/');
  if(remote||name==='/api/local-weights') {
    if(!weights) return end(404);
    const port=String(req.socket.localPort);
    if(req.headers.host!=='127.0.0.1:'+port && req.headers.host!=='localhost:'+port) return end(403);
    if(!remote) {
      try {
        const body=JSON.stringify(await catalog(weights));
        res.writeHead(200,{'Content-Type':'application/json','Cache-Control':'no-store'}).end(body);
      } catch { end(404); }
      return;
    }
    root=weights;
    name=name.slice('/weights'.length);
  } else if(weights) res.setHeader('X-Local-Weights','1');
  const parts = name === '/' ? ['index.html'] : name.slice(1).split('/');
  if (parts.some(forbidden)) return end(403);

  try {
    const file = await fs.realpath(path.join(root, ...parts));
    const relative = path.relative(root, file);
    if (path.isAbsolute(relative) || relative.split(path.sep).some(forbidden)) return end(403);
    const stat=await fs.stat(file);
    if (!stat.isFile()) return end(404);
    if(remote) return streamWeight(file,stat.size,req,res);
    const data = await fs.readFile(file);
    res.writeHead(200, {
      'Content-Type': mime.get(path.extname(file).toLowerCase()) ?? 'application/octet-stream',
      'Content-Length': data.length,
      'Cache-Control': 'no-store',
      'X-Content-Type-Options': 'nosniff',
      'Content-Security-Policy': "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; media-src 'self' blob:; worker-src 'self' blob:; connect-src 'self' http://127.0.0.1:* http://localhost:* ws://127.0.0.1:* ws://localhost:*; object-src 'none'; base-uri 'none'",
    });
    res.end(req.method === 'HEAD' ? undefined : data);
  } catch {
    end(404);
  }
}

export async function startServer({
  weightsDir = null, rootDir = import.meta.dirname, host = '127.0.0.1', port = Number(process.env.PORT ?? 0),
} = {}) {
  if (host !== '127.0.0.1') throw new Error('Loopback only');
  const root = await fs.realpath(rootDir);
  const weights=weightsDir===null?null:await fs.realpath(weightsDir);
  if(weights&&(!(await fs.stat(weights)).isDirectory()||weights.split(path.sep).some(x=>/^\.git$/i.test(x))))
    throw Error('Invalid weights directory');
  const server = createServer((req, res) => serve(root, weights, req, res));
  await new Promise((resolve, reject) => {
    server.once('error', reject);
    server.listen(port, host, resolve);
  });
  return server;
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const index=process.argv.indexOf('--weights-dir');
  if(index>=0&&!process.argv[index+1]) throw Error('Missing --weights-dir path');
  startServer({weightsDir:index<0?null:process.argv[index+1]}).then(server => console.log('http://127.0.0.1:' + server.address().port));
}
