import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import type { CompactionSettings } from "../src/core/compaction/index.js";
import {
	effectiveCompactionSettings,
	estimateTokens,
	prepareCompaction,
	shouldCompact,
} from "../src/core/compaction/index.js";

type Entry = Parameters<typeof prepareCompaction>[0][number];

const settings: CompactionSettings = {
	enabled: true,
	reserveTokens: 16384,
	keepRecentTokens: 20000,
};

// A window smaller than either default budget. Real: one deployment behind the
// LiteLLM alias local/gemma-4-31b-qat declares exactly this.
const SMALL_WINDOW = 12288;

describe("effectiveCompactionSettings", () => {
	it("scales both budgets down to a small window", () => {
		const effective = effectiveCompactionSettings(settings, SMALL_WINDOW);
		expect(effective.reserveTokens).toBe(3072);
		expect(effective.keepRecentTokens).toBe(6144);
	});

	it("leaves budgets untouched when the window is large enough", () => {
		expect(effectiveCompactionSettings(settings, 272000)).toEqual(settings);
	});

	it("returns the raw settings when the window is unknown", () => {
		expect(effectiveCompactionSettings(settings, 0)).toEqual(settings);
	});
});

describe("shouldCompact with a window smaller than the reserve", () => {
	// Before scaling, `contextWindow - reserveTokens` went negative for such a
	// model, so the comparison was true for any positive usage and compaction
	// fired on every single turn.
	it("keeps the threshold positive instead of firing on every turn", () => {
		expect(shouldCompact(1, SMALL_WINDOW, settings)).toBe(false);
		expect(shouldCompact(9216, SMALL_WINDOW, settings)).toBe(false);
		expect(shouldCompact(9217, SMALL_WINDOW, settings)).toBe(true);
	});

	// The scaling must not move the trigger for models that were already fine,
	// otherwise it trades one silent behaviour change for another.
	it("leaves a large window on the flat reserve", () => {
		expect(shouldCompact(255615, 272000, settings)).toBe(false);
		expect(shouldCompact(255617, 272000, settings)).toBe(true);
	});

	it("respects a reserve smaller than a quarter of the window", () => {
		const small: CompactionSettings = { ...settings, reserveTokens: 1000 };
		expect(shouldCompact(11287, SMALL_WINDOW, small)).toBe(false);
		expect(shouldCompact(11289, SMALL_WINDOW, small)).toBe(true);
	});

	it("stays disabled when compaction is off or the window is unknown", () => {
		expect(shouldCompact(999999, SMALL_WINDOW, { ...settings, enabled: false })).toBe(false);
		expect(shouldCompact(999999, 0, settings)).toBe(false);
	});
});

describe("prepareCompaction on a small window", () => {
	// The recorded session predates entry ids, and prepareCompaction refuses a
	// branch whose kept entry has none. Ids are the only thing added here; the
	// conversation itself is the real recorded one.
	const entries: Entry[] = readFileSync(
		fileURLToPath(new URL("fixtures/before-compaction.jsonl", import.meta.url)),
		"utf-8",
	)
		.split("\n")
		.filter((line) => line.trim().length > 0)
		.map((line, index) => ({ id: `entry-${index}`, ...JSON.parse(line) }) as Entry);

	// Scaling the trigger alone would only move the loop: the cut point would
	// still try to retain 20,000 tokens of history that a 12,288 token window
	// cannot hold, so the very next turn would exceed the threshold again.
	it("retains less history than it would on an unknown window", () => {
		const unscaled = prepareCompaction(entries, settings);
		const scaled = prepareCompaction(entries, settings, SMALL_WINDOW);

		expect(unscaled).toBeDefined();
		expect(scaled).toBeDefined();
		expect(scaled?.messagesToSummarize.length).toBeGreaterThan(unscaled?.messagesToSummarize.length ?? 0);
	});

	it("keeps a large window on the unscaled cut point", () => {
		const unscaled = prepareCompaction(entries, settings);
		const large = prepareCompaction(entries, settings, 272000);

		expect(large?.firstKeptEntryId).toBe(unscaled?.firstKeptEntryId);
	});
});

describe("estimateTokens image accounting", () => {
	// Tool results have always carried an allowance for images. User messages
	// counted them as literally nothing, so a pasted screenshot moved the
	// estimate not at all while costing the request over a thousand tokens.
	it("charges for an image in a user message", () => {
		const withText = estimateTokens({
			role: "user",
			content: [{ type: "text", text: "look at this" }],
			timestamp: Date.now(),
		} as never);
		const withImage = estimateTokens({
			role: "user",
			content: [
				{ type: "text", text: "look at this" },
				{ type: "image", data: "", mimeType: "image/png" },
			],
			timestamp: Date.now(),
		} as never);

		expect(withImage - withText).toBe(1200);
	});

	it("charges the same for an image in a tool result", () => {
		const withText = estimateTokens({
			role: "toolResult",
			toolCallId: "t1",
			toolName: "read",
			content: [{ type: "text", text: "look at this" }],
			isError: false,
			timestamp: Date.now(),
		} as never);
		const withImage = estimateTokens({
			role: "toolResult",
			toolCallId: "t1",
			toolName: "read",
			content: [
				{ type: "text", text: "look at this" },
				{ type: "image", data: "", mimeType: "image/png" },
			],
			isError: false,
			timestamp: Date.now(),
		} as never);

		expect(withImage - withText).toBe(1200);
	});
});
