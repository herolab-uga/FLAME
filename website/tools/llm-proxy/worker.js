// FLaME demo model server: an OpenAI-compatible /v1/chat/completions endpoint on Cloudflare
// Workers AI (Qwen), so visitors of the project page can run the demo with nothing to download
// and no key. The page sends FLaME's prompt; this worker forwards it to one fixed model.
//
// Limits: only the origins in ALLOWED_ORIGINS, at most 4 messages and 40k characters per request,
// at most 400 output tokens, and (when the LIMITER binding exists) 20 requests per minute per IP.
// The free Workers AI allowance is 10,000 neurons per day; past it, requests return 429 until
// the next UTC day.

const json = (body, status, headers) => new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json', ...headers } });

/** Qwen3 is a hybrid reasoning model: ask for a direct answer and drop any reasoning block. */
const noThink = (model) => /qwen3|qwq/i.test(model);
const stripThink = (t) => String(t ?? '').replace(/<think>[\s\S]*?<\/think>/g, '').replace(/^[\s\S]*<\/think>/, '').trim();

export default {
  async fetch(request, env) {
    const allowed = (env.ALLOWED_ORIGINS || 'https://herolab-uga.github.io').split(',').map((s) => s.trim()).filter(Boolean);
    const origin = request.headers.get('Origin') || '';
    const cors = {
      'Access-Control-Allow-Origin': allowed.includes(origin) ? origin : allowed[0],
      'Access-Control-Allow-Methods': 'POST, OPTIONS',
      'Access-Control-Allow-Headers': 'Content-Type',
      'Access-Control-Max-Age': '600',
      Vary: 'Origin',
    };
    if (request.method === 'OPTIONS') return new Response(null, { status: 204, headers: cors });
    const url = new URL(request.url);
    if (request.method !== 'POST' || !url.pathname.endsWith('/chat/completions')) return json({ error: { message: 'Use POST /v1/chat/completions.' } }, 404, cors);
    if (!allowed.includes(origin)) return json({ error: { message: 'This model server only answers the FLaME project page.' } }, 403, cors);

    if (env.LIMITER) {
      const { success } = await env.LIMITER.limit({ key: request.headers.get('CF-Connecting-IP') || 'unknown' });
      if (!success) return json({ error: { message: 'Too many requests. Wait a minute and try again.' } }, 429, { ...cors, 'Retry-After': '30' });
    }

    let body;
    try { body = await request.json(); } catch { return json({ error: { message: 'The request body is not JSON.' } }, 400, cors); }
    const msgs = Array.isArray(body?.messages) ? body.messages : [];
    if (!msgs.length || msgs.length > 4) return json({ error: { message: 'Send 1 to 4 messages.' } }, 400, cors);
    const messages = msgs.map((m) => ({ role: ['system', 'user', 'assistant'].includes(m?.role) ? m.role : 'user', content: String(m?.content ?? '') }));
    if (messages.reduce((n, m) => n + m.content.length, 0) > 40000) return json({ error: { message: 'The prompt is too long.' } }, 413, cors);

    const model = env.MODEL || '@cf/qwen/qwen3-30b-a3b-fp8';
    if (noThink(model)) { const last = messages[messages.length - 1]; last.content = `${last.content}\n/no_think`; }
    const max_tokens = Math.max(16, Math.min(400, Number(body.max_tokens) || 320));
    const temperature = Math.max(0, Math.min(1, Number(body.temperature ?? 0)));

    let out;
    try { out = await env.AI.run(model, { messages, max_tokens, temperature }); }
    catch (e) {
      const msg = String(e?.message || e);
      const quota = /limit|quota|neuron|429|capacity/i.test(msg);
      return json({ error: { message: quota ? 'The free daily allowance of the model server is used up. It resets at 00:00 UTC.' : `The model failed: ${msg.slice(0, 200)}` } }, quota ? 429 : 502, quota ? { ...cors, 'Retry-After': '3600' } : cors);
    }
    const text = stripThink(out?.response ?? out?.choices?.[0]?.message?.content ?? out?.result?.response ?? '');
    return json({
      id: `flame-${Date.now().toString(36)}`, object: 'chat.completion', created: Math.floor(Date.now() / 1000), model,
      choices: [{ index: 0, message: { role: 'assistant', content: text }, finish_reason: 'stop' }],
      usage: out?.usage ?? undefined,
    }, 200, cors);
  },
};
