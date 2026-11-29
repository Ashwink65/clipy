import { mkdirSync, rmSync, writeFileSync } from "node:fs";
import { availableParallelism } from "node:os";
import { join } from "node:path";
import { afterAll, describe, expect, it } from "vitest";
import { resolveThreads, transcribe } from "../src/index.js";
import { recognizerConfig, transcribeLocal } from "../src/local.js";
import { audioInput, tempDir } from "./helpers.js";

describe("resolveThreads", () => {
  it("defaults to max(1, min(4, floor(available / 2)))", () => {
    expect(resolveThreads(undefined, 1)).toBe(1);
    expect(resolveThreads(undefined, 2)).toBe(1);
    expect(resolveThreads(undefined, 4)).toBe(2);
    expect(resolveThreads(undefined, 8)).toBe(4);
    expect(resolveThreads(undefined, 16)).toBe(4);
  });

  it("accepts explicit integer counts from 1 to available", () => {
    expect(resolveThreads(1, 8)).toBe(1);
    expect(resolveThreads(6, 8)).toBe(6);
    expect(resolveThreads(8, 8)).toBe(8);
    const hostMax = Math.max(1, availableParallelism());
    expect(resolveThreads(hostMax)).toBe(hostMax);
  });

  it("rejects out-of-range and non-integer thread counts", () => {
    expect(() => resolveThreads(0, 8)).toThrow(/threads must be an integer from 1 to 8/);
    expect(() => resolveThreads(-2, 8)).toThrow(/threads must be an integer from 1 to 8/);
    expect(() => resolveThreads(9, 8)).toThrow(/threads must be an integer from 1 to 8/);
    expect(() => resolveThreads(2.5, 8)).toThrow(/threads must be an integer from 1 to 8/);
    expect(() => resolveThreads(Number.NaN, 8)).toThrow(/threads must be an integer from 1 to 8/);
  });
});

describe("recognizerConfig", () => {
  it("passes numThreads to both local model configs", () => {
    const parakeet = recognizerConfig("english-fast", "/tmp/models", 6) as { modelConfig: { numThreads: number } };
    const whisper = recognizerConfig("multilingual", "/tmp/models", 3) as { modelConfig: { numThreads: number } };
    expect(parakeet.modelConfig.numThreads).toBe(6);
    expect(whisper.modelConfig.numThreads).toBe(3);
  });
});

describe("threads validation before starting", () => {
  it("rejects invalid threads in transcribe before probing or extracting", async () => {
    const stages: string[] = [];
    await expect(
      transcribe(
        "/nonexistent/missing-recording.mp4",
        { kind: "local", model: "english-fast" },
        { threads: 0, onProgress: (p) => stages.push(p.stage) },
      ),
    ).rejects.toThrow(/threads must be an integer from 1 to/);
    expect(stages).toEqual([]);
  });

  it("rejects invalid threads in transcribeLocal before checking the model", async () => {
    const tooMany = Math.max(1, availableParallelism()) + 1;
    await expect(transcribeLocal(await audioInput(1), "english-fast", tempDir(), undefined, tooMany)).rejects.toThrow(
      /threads must be an integer from 1 to/,
    );
  });
});

describe("transcribeLocal gaps across trimmed and overlap pieces", () => {
  const dirs: string[] = [];
  afterAll(() => {
    for (const d of dirs) rmSync(d, { recursive: true, force: true });
  });

  function setupFakeLocal(failOnCall?: number): { modelDir: string; enginePath: string } {
    const root = tempDir("clipy-local-gap-");
    dirs.push(root);
    const modelDir = join(root, "models");
    const englishFast = join(modelDir, "english-fast");
    mkdirSync(englishFast, { recursive: true });
    writeFileSync(join(englishFast, "model.int8.onnx"), "fake-model");
    writeFileSync(join(englishFast, "tokens.txt"), "ok 0\n");
    writeFileSync(join(englishFast, ".installed.json"), JSON.stringify({ version: "parakeet-tdt-ctc-110m-en-int8-1" }));

    const enginePath = join(root, "fake-sherpa.cjs");
    writeFileSync(
      enginePath,
      [
        "let calls = 0;",
        "exports.OfflineRecognizer = {",
        "  async createAsync() {",
        "    return {",
        "      createStream() {",
        "        return { acceptWaveform() {} };",
        "      },",
        "      async decodeAsync() {",
        "        calls++;",
        ...(failOnCall !== undefined ? [`        if (calls === ${failOnCall}) throw new Error("decode failed");`] : []),
        '        return { text: "ok", tokens: [" ok"], timestamps: [0.2], lang: "en" };',
        "      },",
        "    };",
        "  },",
        "};",
        "",
      ].join("\n"),
    );
    return { modelDir, enginePath };
  }

  it("skips a silent-core piece even when speech sits in its overlap, instead of dropping the gap or inverting it", async () => {
    const { modelDir, enginePath } = setupFakeLocal();
    const base = await audioInput(360, [{ startSec: 129, endSec: 270 }]);
    dirs.push(join(base.wavPath, ".."));
    const input = { ...base, noSpeech: async () => [{ startSec: 129, endSec: 270 }] };

    const r = await transcribeLocal(input, "english-fast", modelDir, enginePath);
    expect(r.gaps).toEqual([{ startMs: 130_000, endMs: 199_500, reason: "no speech detected" }]);
  });

  it("never emits an inverted gap when a piece following overlap speech fails", async () => {
    const { modelDir, enginePath } = setupFakeLocal(2);
    const base = await audioInput(360, [{ startSec: 129, endSec: 270 }]);
    dirs.push(join(base.wavPath, ".."));
    const input = { ...base, noSpeech: async () => [{ startSec: 129, endSec: 270 }] };

    const r = await transcribeLocal(input, "english-fast", modelDir, enginePath);
    for (const g of r.gaps) expect(g.endMs).toBeGreaterThanOrEqual(g.startMs);
    expect(r.gaps).toEqual([
      { startMs: 130_000, endMs: 199_500, reason: "no speech detected" },
      { startMs: 199_500, endMs: 360_000, reason: "the local model could not transcribe this part" },
    ]);
  });

  it("reports the full owned core as a gap when a trimmed piece fails", async () => {
    const { modelDir, enginePath } = setupFakeLocal(2);
    const base = await audioInput(300, []);
    dirs.push(join(base.wavPath, ".."));
    const input = { ...base, noSpeech: async () => [{ startSec: 120, endSec: 240 }] };

    const r = await transcribeLocal(input, "english-fast", modelDir, enginePath);
    expect(r.gaps).toEqual([{ startMs: 130_000, endMs: 300_000, reason: "the local model could not transcribe this part" }]);
  });
});
