interface ServiceEnv { VPC_SERVICE: Fetcher; API_ORIGIN: string }
const reads = new Set(['/health','/opportunity','/recommend','/compare','/simulate','/benchmark']);
const base = {'Cache-Control':'no-store','X-Content-Type-Options':'nosniff'};
const fail = (status: number,detail: string)=>Response.json({detail},{status,headers:base});
export default {
  async fetch(req: Request,env: ServiceEnv) {
    const url=new URL(req.url);
    const upload=url.pathname==='/csv';
    if (!upload && !reads.has(url.pathname)) return fail(404,'Not Found');
    if (req.method!==(upload?'POST':'GET')) return fail(405,'Method not allowed');
    const headers=new Headers({Accept:'application/json'});
    if (url.pathname!=='/health') {
      const token=req.headers.get('Authorization');
      if (!token || !/^Bearer \S+$/i.test(token)) return fail(401,'Unauthorized');
      headers.set('Authorization',token);
    }
    let body;
    if (upload) {
      if (req.headers.get('content-type')?.split(';')[0].trim().toLowerCase()!=='text/csv')
        return fail(415,'Use text/csv');
      const size=Number(req.headers.get('content-length'));
      if (!Number.isInteger(size)||size<1) return fail(411,'Content-Length required');
      if (size>131072) return fail(413,'CSV exceeds 128 KiB');
      body=await req.arrayBuffer();
      if (body.byteLength!==size) return fail(400,'Size mismatch');
      headers.set('Content-Type','text/csv');
    }
    try {
      const origin = new URL(env.API_ORIGIN);
      if (!['http:', 'https:'].includes(origin.protocol) || origin.username || origin.password ||
          origin.search || origin.hash || origin.pathname !== '/' || origin.hostname === 'api.example.com')
        return fail(503,'Configure the private API origin');
      const target = origin.origin + url.pathname + url.search;
      const upstream=await env.VPC_SERVICE.fetch(new Request(target,{method:req.method,headers,body,redirect:'manual'}));
      if (!upstream.headers.get('content-type')?.includes('application/json') ||
          (upstream.status>=300 && upstream.status<400)) return fail(502,'Unexpected origin response');
      return new Response(upstream.body,{status:upstream.status,headers:{...base,'Content-Type':'application/json'}});
    } catch {return fail(503,'Sales service unavailable');}
  }
};
