import { describe, expect, it } from "vitest";
import type { CompactionSettings } from "../src/core/compaction/index.js";
import { estimateTokens, shouldCompact } from "../src/core/compaction/index.js";

const settings: CompactionSettings = {
	enabled: true,
	reserveTokens: 16384,
	keepRecentTokens: 20000,
};

describe("shouldCompact with a window smaller than the reserve", () => {
	// A model may legitimately declare less context than the flat reserve. Before
	// the clamp, `contextWindow - reserveTokens` went negative for such a model,
	// so the comparison was true for any positive usage and compaction fired on
	// every single turn.
	it("keeps the threshold positive instead of firing on every turn", () => {
		expect(shouldCompact(1, 12288, settings)).toBe(false);
		expect(shouldCompact(9216, 12288, settings)).toBe(false);
		expect(shouldCompact(9217, 12288, settings)).toBe(true);
	});

	it("still fires as the small window fills up", () => {
		expect(shouldCompact(12000, 12288, settings)).toBe(true);
	});

	// The clamp must not move the trigger for models that were already fine,
	// otherwise it trades one silent behaviour change for another.
	it("leaves a large window on the flat reserve", () => {
		expect(shouldCompact(255615, 272000, settings)).toBe(false);
		expect(shouldCompact(255617, 272000, settings)).toBe(true);
	});

	it("respects a reserve smaller than a quarter of the window", () => {
		const small: CompactionSettings = { ...settings, reserveTokens: 1000 };
		expect(shouldCompact(11287, 12288, small)).toBe(false);
		expect(shouldCompact(11289, 12288, small)).toBe(true);
	});

	it("stays disabled when compaction is off or the window is unknown", () => {
		expect(shouldCompact(999999, 12288, { ...settings, enabled: false })).toBe(false);
		expect(shouldCompact(999999, 0, settings)).toBe(false);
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

		expect(withImage).toBeGreaterThan(withText);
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
