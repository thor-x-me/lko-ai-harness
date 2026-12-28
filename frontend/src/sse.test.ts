import { describe, expect, it } from "vitest";
import { readSse, SseParser } from "./sse";

describe("SseParser", () => {
  it("parses the harness's frames, with ids", () => {
    const parser = new SseParser();
    const out = parser.feed('id: r1:1\nevent: run_started\ndata: {"model":"m"}\n\n');
    expect(out).toEqual([{ id: "r1:1", event: "run_started", data: '{"model":"m"}' }]);
  });

  it("joins chunks split anywhere, and CRLF line ends", () => {
    const parser = new SseParser();
    const frame = "id: r1:2\r\nevent: text_delta\r\ndata: {\"text\":\"hi\"}\r\n\r\n";
    const out = [...frame].flatMap((char) => parser.feed(char));
    expect(out).toEqual([{ id: "r1:2", event: "text_delta", data: '{"text":"hi"}' }]);
  });

  it("skips heartbeats and keeps multi-line data", () => {
    const parser = new SseParser();
    const out = parser.feed(": ping\n\ndata: a\ndata: b\n\n");
    expect(out).toEqual([{ event: "message", data: "a\nb" }]);
  });

  it("keeps the last id for later events, as EventSource does", () => {
    const parser = new SseParser();
    const out = parser.feed("id: r1:3\ndata: x\n\ndata: y\n\n");
    expect(out.map((m) => m.id)).toEqual(["r1:3", "r1:3"]);
  });

  it("reads a byte stream, including UTF-8 split across chunks", async () => {
    const bytes = new TextEncoder().encode('event: text_delta\ndata: {"text":"héllo ✓"}\n\n');
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        for (let i = 0; i < bytes.length; i += 3) controller.enqueue(bytes.slice(i, i + 3));
        controller.close();
      },
    });
    const seen: string[] = [];
    await readSse(body, (m) => seen.push(JSON.parse(m.data).text));
    expect(seen).toEqual(["héllo ✓"]);
  });
});
