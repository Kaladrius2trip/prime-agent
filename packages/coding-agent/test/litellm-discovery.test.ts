import { describe, expect, it } from "vitest";
import { buildModels, type Deployment, readDeployment } from "../examples/extensions/litellm-discovery/index.js";

function deployment(name: string, maxInput?: number, maxOutput?: number, mode?: string): Deployment {
	const result: Deployment = { name };
	if (maxInput !== undefined) result.maxInput = maxInput;
	if (maxOutput !== undefined) result.maxOutput = maxOutput;
	if (mode !== undefined) result.mode = mode;
	return result;
}

describe("litellm discovery", () => {
	it("registers a single bounded deployment with its declared window", () => {
		const { models, heterogeneous, unbounded } = buildModels([deployment("codex/gpt-5.6-sol", 272000, 128000)]);

		expect(models).toHaveLength(1);
		expect(models[0]).toMatchObject({
			id: "codex/gpt-5.6-sol",
			contextWindow: 272000,
			maxTokens: 128000,
		});
		expect(heterogeneous).toEqual([]);
		expect(unbounded).toEqual([]);
	});

	// simple-shuffle picks a deployment per request, so only the smallest window
	// holds for every request. Anything larger fails intermittently.
	it("uses the smallest window when deployments of one alias disagree", () => {
		const { models, heterogeneous } = buildModels([
			deployment("local/gemma-4-31b-qat", 12288, 4096),
			deployment("local/gemma-4-31b-qat", 57344, 8192),
		]);

		expect(models).toHaveLength(1);
		expect(models[0]?.contextWindow).toBe(12288);
		expect(models[0]?.maxTokens).toBe(4096);
		expect(heterogeneous).toHaveLength(1);
		expect(heterogeneous[0]).toContain("12288 / 57344");
	});

	// The blocker case: a bound derived from the declared half is fiction,
	// because the router may serve the silent deployment next.
	it("skips an alias when any deployment declares no window", () => {
		const { models, unbounded } = buildModels([
			deployment("local/gemma-4-31b-qat", 12288),
			deployment("local/gemma-4-31b-qat"),
		]);

		expect(models).toEqual([]);
		expect(unbounded).toEqual(["local/gemma-4-31b-qat"]);
	});

	it("skips an alias where nothing declares a window", () => {
		const { models, unbounded } = buildModels([deployment("openrouter/some/model")]);

		expect(models).toEqual([]);
		expect(unbounded).toEqual(["openrouter/some/model"]);
	});

	it("includes unbounded aliases at a floor only when explicitly allowed", () => {
		const { models, unbounded } = buildModels(
			[deployment("openrouter/some/model"), deployment("openrouter/some/model", 8000)],
			true,
		);

		expect(unbounded).toEqual(["openrouter/some/model"]);
		expect(models).toHaveLength(1);
		// The one declared value still wins over the floor: it is evidence, the
		// floor is only a placeholder for the silent deployment.
		expect(models[0]?.contextWindow).toBe(8000);
	});

	it("drops non-chat modes so they never reach the model picker", () => {
		const { models } = buildModels([
			deployment("text-embedding-qwen3-embedding-8b", 8192, undefined, "embedding"),
			deployment("rerank-qwen3-4b", 8192, undefined, "rerank"),
			deployment("codex/gpt-5.6-sol", 272000, 128000),
		]);

		expect(models.map((m) => m.id)).toEqual(["codex/gpt-5.6-sol"]);
	});

	it("derives capabilities from the model name, defaulting to plain text", () => {
		const { models } = buildModels([
			deployment("meridian/claude-opus-5", 1000000, 128000),
			deployment("local/gemma-4-31b-qat-long", 57344, 8192),
			deployment("local/nvidia/Qwen3.6-35B-A3B-NVFP4", 126976, 4096),
		]);

		const byId = new Map(models.map((m) => [m.id, m]));
		expect(byId.get("meridian/claude-opus-5")).toMatchObject({
			reasoning: true,
			input: ["text", "image"],
		});
		expect(byId.get("local/gemma-4-31b-qat-long")).toMatchObject({
			reasoning: false,
			input: ["text"],
			compat: { supportsDeveloperRole: false, supportsReasoningEffort: false },
		});
		expect(byId.get("local/nvidia/Qwen3.6-35B-A3B-NVFP4")).toMatchObject({
			reasoning: false,
			input: ["text"],
		});
	});

	it("falls back to a quarter of the window when no output limit is declared", () => {
		const { models } = buildModels([deployment("local/some-model", 32768)]);

		expect(models[0]?.maxTokens).toBe(8192);
	});

	describe("readDeployment", () => {
		it("accepts a well formed row", () => {
			expect(
				readDeployment({
					model_name: "codex/gpt-5.6-sol",
					model_info: { max_input_tokens: 272000, max_output_tokens: 128000, mode: "responses" },
				}),
			).toEqual({
				name: "codex/gpt-5.6-sol",
				maxInput: 272000,
				maxOutput: 128000,
				mode: "responses",
			});
		});

		it("drops rows without a usable name", () => {
			expect(readDeployment({ model_info: { max_input_tokens: 100 } })).toBeUndefined();
			expect(readDeployment({ model_name: "" })).toBeUndefined();
			expect(readDeployment(null)).toBeUndefined();
			expect(readDeployment("codex/gpt-5.6-sol")).toBeUndefined();
		});

		// null is what LiteLLM actually returns for undeclared limits, and it must
		// read as "no window" rather than as a number.
		it("treats null and non-numeric limits as undeclared", () => {
			expect(
				readDeployment({
					model_name: "openrouter/openai/gpt-5.6-luna",
					model_info: { max_input_tokens: null, max_output_tokens: "128000" },
				}),
			).toEqual({ name: "openrouter/openai/gpt-5.6-luna" });
		});
	});
});
