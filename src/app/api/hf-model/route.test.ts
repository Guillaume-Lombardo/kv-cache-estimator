import { afterEach, expect, it, vi } from "vitest";
import { GET } from "./route";

afterEach(() => {
  vi.unstubAllEnvs();
  vi.unstubAllGlobals();
});

it("fetches metadata and config anonymously even with server and caller credentials", async () => {
  vi.stubEnv("HF_TOKEN", "test-only");
  const hub = vi.fn<typeof fetch>()
    .mockResolvedValueOnce(Response.json({ sha: "abc" }))
    .mockResolvedValueOnce(Response.json({ hidden_size: 128 }));
  vi.stubGlobal("fetch", hub);
  const response = await GET(new Request("http://localhost/api/hf-model?repo=org/name", {
    headers: { Authorization: "Bearer caller" },
  }));
  expect(response.status).toBe(200);
  expect(hub).toHaveBeenCalledTimes(2);
  for (const [, init] of hub.mock.calls) expect(new Headers(init?.headers).has("Authorization")).toBe(false);
});

it("directs denied imports to the CLI", async () => {
  vi.stubGlobal("fetch", async () => new Response(null, { status: 401 }));
  const response = await GET(new Request("http://localhost/api/hf-model?repo=org/private"));
  expect(response.status).toBe(403);
  expect((await response.json()).error).toContain("CLI");
});
