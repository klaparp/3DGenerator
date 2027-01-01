#!/usr/bin/env node
// Local demo with fake AI answers (free): pnpm build && pnpm demo
import { serve } from "./serve.mjs";
const s = await serve({ port: 3390, ai: true });
console.log(`Demo with fake AI: ${s.url}  (Ctrl+C stops it and deletes its data)`);
process.on("SIGINT", async () => { await s.stop(); process.exit(0); });
setInterval(() => {}, 1 << 30);
