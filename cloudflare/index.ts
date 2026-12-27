interface ServiceEnv { VPC_SERVICE: Fetcher }
const allowed = new Set(["/health", "/opportunity", "/recommend", "/compare", "/simulate", "/benchmark"]);
export default {
  async fetch(req: Request, env: ServiceEnv): Promise<Response> {
    const url = new URL(req.url);
    const error = (status: number, detail: string) => Response.json({detail}, {status, headers: {"Cache-Control":"no-store"}});
    if (!allowed.has(url.pathname)) return error(404,"Not Found");
    if (req.method !== "GET") return error(405,"Method not allowed");
    const headers = new Headers({Accept:"application/json"});
    if (url.pathname !== "/health") {
      const token = req.headers.get("Authorization");
      if (!token || !/^Bearer \S+$/i.test(token)) return error(401,"Unauthorized");
      headers.set("Authorization",token);
    }
    try {
      const upstream = await env.VPC_SERVICE.fetch(new Request("http://127.0.0.1:8000"+url.pathname+url.search,{headers,redirect:"manual"}));
      if (!upstream.headers.get("content-type")?.includes("application/json") || (upstream.status>=300 && upstream.status<400)) return error(502,"Unexpected origin response");
      return new Response(upstream.body,{status:upstream.status,headers:{"Content-Type":"application/json","Cache-Control":"no-store","X-Content-Type-Options":"nosniff"}});
    } catch { return error(503,"Sales service unavailable"); }
  }
};
