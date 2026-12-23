import { fetchHfModel, HfFetchError } from "@/lib/hf-fetch";

export const dynamic = "force-dynamic";

/**
 * GET /api/hf-model?repo=org/name[&revision=…] — config.json and parameter count from the Hugging Face Hub,
 * fetched anonymously. Never lend server credentials to callers of this public route.
 */
export async function GET(request: Request) {
  const params = new URL(request.url).searchParams;
  const repo = params.get("repo") ?? "";
  try {
    const envelope = await fetchHfModel(repo, { revision: params.get("revision") || undefined });
    return Response.json(envelope);
  } catch (e) {
    const status = e instanceof HfFetchError ? e.status : 500;
    return Response.json({ error: (e as Error).message }, { status });
  }
}
