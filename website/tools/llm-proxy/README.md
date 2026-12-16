# Hosted model for the project page

The demo on the project page runs best with a hosted model: visitors download nothing and need no key.
This folder is a Cloudflare Worker that serves Qwen3-30B-A3B from Cloudflare Workers AI through an
OpenAI-compatible `/v1/chat/completions` endpoint. It answers only the origins listed in
`ALLOWED_ORIGINS`, caps each request, and limits each visitor to 20 requests per minute.

Cost: Workers AI includes 10,000 neurons per day for free, which is several hundred demo questions.
Past that, the worker returns 429 until 00:00 UTC (or add the Workers Paid plan).

## Deploy (about five minutes)

1. Create a free Cloudflare account at https://dash.cloudflare.com/sign-up.
2. From this folder, sign in and deploy:

   ```bash
   cd website/tools/llm-proxy
   npx wrangler login        # or: export CLOUDFLARE_API_TOKEN=... (Workers Scripts: Edit, Workers AI: Read)
   npx wrangler deploy
   ```

   Wrangler prints the address, for example `https://flame-llm.<your-subdomain>.workers.dev`.
3. Put that address, with `/v1`, into `website/site.config.js`:

   ```js
   llm: { hosted: { url: 'https://flame-llm.<your-subdomain>.workers.dev/v1', model: '@cf/qwen/qwen3-30b-a3b-fp8', label: 'Qwen3-30B-A3B' } },
   ```

4. Push. The demo then starts with "Qwen, hosted" on this server. Without the address, the demo
   offers Qwen through Puter (each visitor's free Puter guest account), Qwen in the browser
   (WebLLM, needs WebGPU) and a custom endpoint.

To allow another page (for example a preview), add its origin to `ALLOWED_ORIGINS` in `wrangler.toml`
and deploy again. To use another Workers AI model, change `MODEL`.
