/**
 * Native LiteLLM model discovery.
 *
 * Context-window failures share one shape: a token limit written down in one
 * place and enforced in another. prime-agent keeps `models.json`, LiteLLM keeps
 * `max_input_tokens`, and nothing compares them. On the author's host
 * `codex/gpt-5.6-sol` drifted by 0.8 percent and produced a hard 400, while the
 * default `local/gemma-4-31b-qat` was absent from `models.json` entirely, so the
 * agent invented a window for its own default model even though one deployment
 * behind that alias allows 12,288 tokens.
 *
 * So limits come from the component that enforces them, and only from there.
 *
 * A LiteLLM `model_name` can front several deployments. With
 * `routing_strategy: simple-shuffle` the router picks one per request, so an
 * alias is only safe when EVERY deployment declares a limit, and the usable
 * value is the smallest of them. If even one deployment is silent, no bound
 * holds for the next request, and the alias is skipped rather than guessed at.
 *
 * Capabilities (reasoning, image input, compat quirks) are not in
 * `/model/info`, so they stay declared here. Numbers something enforces come
 * from the enforcer; behaviour only the client knows stays with the client.
 */
import type { ExtensionAPI, ProviderModelConfig } from "../../../src/core/extensions/types.js";

const PROVIDER = "litellm";
const DEFAULT_BASE_URL = "http://127.0.0.1:4000/v1";
const UNDECLARED_FLOOR = 32768;
const FETCH_TIMEOUT_MS = 5000;

/** Modes that are not chat models and must never reach the model picker. */
const NON_CHAT_MODES = new Set(["embedding", "rerank", "moderation", "audio_transcription"]);

type Capability = Pick<ProviderModelConfig, "reasoning" | "input"> &
	Partial<Pick<ProviderModelConfig, "compat" | "thinkingLevelMap">>;

/**
 * Declared per model-name prefix, longest match wins. Anything unmatched is a
 * plain text model without reasoning: claiming a capability the backend lacks
 * breaks requests, omitting one only costs a feature.
 */
const CAPABILITIES: Array<[string, Capability]> = [
	["meridian/", { reasoning: true, input: ["text", "image"] }],
	["codex/", { reasoning: true, input: ["text", "image"] }],
	[
		"local/gemma",
		{
			reasoning: false,
			input: ["text"],
			compat: { supportsDeveloperRole: false, supportsReasoningEffort: false },
		},
	],
];

export type Deployment = {
	name: string;
	maxInput?: number;
	maxOutput?: number;
	mode?: string;
};

export type DiscoveryResult = {
	models: ProviderModelConfig[];
	/** Aliases whose deployments declared different windows; smallest was used. */
	heterogeneous: string[];
	/** Aliases where at least one deployment declared no window. */
	unbounded: string[];
};

/**
 * Narrow one `/model/info` row. The payload crosses a process boundary, so
 * every field is checked rather than asserted; a row without a usable name is
 * dropped instead of trusted.
 */
export function readDeployment(raw: unknown): Deployment | undefined {
	if (!raw || typeof raw !== "object" || !("model_name" in raw)) return undefined;
	const name: unknown = raw.model_name;
	if (typeof name !== "string" || name.length === 0) return undefined;

	const deployment: Deployment = { name };
	if (!("model_info" in raw)) return deployment;
	const info: unknown = raw.model_info;
	if (!info || typeof info !== "object") return deployment;

	if ("max_input_tokens" in info && typeof info.max_input_tokens === "number") {
		deployment.maxInput = info.max_input_tokens;
	}
	if ("max_output_tokens" in info && typeof info.max_output_tokens === "number") {
		deployment.maxOutput = info.max_output_tokens;
	}
	if ("mode" in info && typeof info.mode === "string") {
		deployment.mode = info.mode;
	}
	return deployment;
}

function capabilityFor(id: string): Capability {
	let best: Capability = { reasoning: false, input: ["text"] };
	let bestLength = -1;
	for (const [prefix, capability] of CAPABILITIES) {
		if (id.startsWith(prefix) && prefix.length > bestLength) {
			best = capability;
			bestLength = prefix.length;
		}
	}
	return best;
}

/**
 * Group deployments by alias and turn each safe alias into a model.
 *
 * Exported for tests: the interesting behaviour is entirely in how partial and
 * conflicting metadata is treated, and that deserves coverage independent of a
 * live gateway.
 */
export function buildModels(deployments: Deployment[], allowUndeclared = false): DiscoveryResult {
	const byName = new Map<string, Deployment[]>();
	for (const deployment of deployments) {
		if (deployment.mode !== undefined && NON_CHAT_MODES.has(deployment.mode)) continue;
		const existing = byName.get(deployment.name);
		if (existing) existing.push(deployment);
		else byName.set(deployment.name, [deployment]);
	}

	const models: ProviderModelConfig[] = [];
	const heterogeneous: string[] = [];
	const unbounded: string[] = [];

	for (const [name, group] of byName) {
		const inputs = group.map((d) => d.maxInput);
		const outputs = group.map((d) => d.maxOutput);

		// Every deployment must declare a window. One silent deployment means the
		// router can serve a request whose real limit nobody knows, and a bound
		// derived from the others would be fiction.
		const bounded = inputs.every((value) => typeof value === "number" && value > 0);
		if (!bounded) {
			unbounded.push(name);
			if (!allowUndeclared) continue;
		}

		// A plain boolean predicate leaves the element type as `number | undefined`,
		// so the guard has to say so explicitly for Math.min and the sort below.
		const isDeclared = (value: number | undefined): value is number => typeof value === "number" && value > 0;
		const declaredInputs = inputs.filter(isDeclared);
		const declaredOutputs = outputs.filter(isDeclared);
		const contextWindow = declaredInputs.length > 0 ? Math.min(...declaredInputs) : UNDECLARED_FLOOR;
		const maxTokens =
			declaredOutputs.length > 0 ? Math.min(...declaredOutputs) : Math.min(8192, Math.floor(contextWindow / 4));

		const distinct = new Set(declaredInputs);
		if (distinct.size > 1) {
			heterogeneous.push(`${name} (${[...distinct].sort((a, b) => a - b).join(" / ")} -> using ${contextWindow})`);
		}

		models.push({
			id: name,
			name,
			...capabilityFor(name),
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
			contextWindow,
			maxTokens,
		});
	}

	models.sort((a, b) => a.id.localeCompare(b.id));
	return { models, heterogeneous, unbounded };
}

export default async function (pi: ExtensionAPI): Promise<void> {
	const baseUrl = process.env.LITELLM_BASE_URL ?? DEFAULT_BASE_URL;
	const apiKey = process.env.LITELLM_API_KEY;
	if (!apiKey) {
		console.warn("[litellm-discovery] LITELLM_API_KEY unset; leaving existing models in place");
		return;
	}

	const root = baseUrl.replace(/\/v1\/?$/, "");
	let rows: unknown[];
	try {
		const response = await fetch(`${root}/model/info`, {
			headers: { Authorization: `Bearer ${apiKey}` },
			signal: AbortSignal.timeout(FETCH_TIMEOUT_MS),
		});
		if (!response.ok) throw new Error(`HTTP ${response.status}`);
		const payload: unknown = await response.json();
		if (!payload || typeof payload !== "object" || !("data" in payload) || !Array.isArray(payload.data)) {
			throw new Error("response had no data array");
		}
		rows = payload.data;
	} catch (err) {
		// Degrade to whatever is already configured rather than starting with no
		// models. A gateway that is down is not a reason to be unable to pick one.
		console.warn(
			`[litellm-discovery] ${root}/model/info unreachable (${String(err)}); leaving existing models in place`,
		);
		return;
	}

	const deployments: Deployment[] = [];
	for (const raw of rows) {
		const deployment = readDeployment(raw);
		if (deployment) deployments.push(deployment);
	}

	const allowUndeclared = process.env.PRIME_LITELLM_ALLOW_UNDECLARED === "1";
	const { models, heterogeneous, unbounded } = buildModels(deployments, allowUndeclared);
	if (models.length === 0) {
		console.warn("[litellm-discovery] gateway declared no bounded models; leaving existing models in place");
		return;
	}

	pi.registerProvider(PROVIDER, {
		name: "LiteLLM",
		baseUrl,
		apiKey,
		api: "openai-completions",
		models,
	});

	console.info(`[litellm-discovery] registered ${models.length} models from ${root}/model/info`);
	if (heterogeneous.length > 0) {
		console.warn(
			`[litellm-discovery] aliases whose deployments disagree on the window, smallest assumed: ${heterogeneous.join(", ")}`,
		);
	}
	if (unbounded.length > 0) {
		const shown = unbounded.slice(0, 8).join(", ");
		const rest = unbounded.length > 8 ? ", ..." : "";
		const action = allowUndeclared ? `included at ${UNDECLARED_FLOOR}` : "skipped";
		console.warn(
			`[litellm-discovery] ${unbounded.length} aliases have a deployment with no declared window and were ${action}: ${shown}${rest}`,
		);
	}
}
