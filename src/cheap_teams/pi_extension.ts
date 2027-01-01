// Connects pi to the Python runner (team.py). The runner owns the money limit, the tools
// of the team and the log. TEAM_SPEC is a file with the address, the model and the tools.
import { readFileSync } from "node:fs";
import { request } from "node:http";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";

export default function (pi: ExtensionAPI) {
	const spec = JSON.parse(readFileSync(process.env.TEAM_SPEC!, "utf8"));
	// Not fetch: it stops after 5 minutes.
	const post = (path: string, body: unknown) =>
		new Promise<any>((done) => {
			// Without the runner there is no money limit, and pi would go on without it.
			const fail = () => process.exit(1);
			const call = request(spec.url + path, { method: "POST" }, (response) => {
				let text = "";
				response.setEncoding("utf8").on("data", (part) => (text += part));
				response.on("end", () => (response.statusCode === 200 ? done(JSON.parse(text)) : fail()));
				response.on("error", fail);
			});
			call.on("error", fail).end(JSON.stringify(body));
		});

	pi.registerProvider("team", {
		baseUrl: spec.baseUrl,
		apiKey: "$TEAM_API_KEY",
		api: spec.model.api,
		models: [spec.model],
	});

	// The runner allows each call, and lowers its token limit to the money that is left.
	pi.on("before_provider_request", async (event, ctx) => {
		const payload = event.payload as Record<string, any>;
		// The runner knows the tokens of the model's own answers, so count only other text.
		const bytes = (value: unknown) => Buffer.byteLength(JSON.stringify(value));
		const own = payload.messages.filter((item: any) => item.role === "assistant");
		const answer = await post("request", { size: bytes(payload) - bytes(own) });
		if (answer.stop) ctx.abort();
		const next = { ...payload, ...spec.extra, max_tokens: Math.max(answer.max_tokens ?? 0, 16) } as any;
		if (answer.only) {
			next.tools = next.tools.filter((tool: any) => answer.only.includes(tool.function.name));
			next.tool_choice = "required";
		}
		if (answer.text) next.messages = [...next.messages, { role: "user", content: answer.text }];
		if (!answer.think) Object.assign(next, spec.quiet);
		return next;
	});
	pi.on("message_end", async (event) => {
		const m = event.message;
		if (m.role !== "assistant") return;
		await post("usage", { usage: m.usage, reason: m.stopReason, error: m.errorMessage });
	});

	for (const tool of spec.tools) {
		pi.registerTool({
			name: tool.name,
			label: tool.name,
			executionMode: "sequential", // save and post in one answer must keep their order
			description: tool.description,
			parameters: Type.Unsafe(tool.parameters),
			async execute(_id, params) {
				const answer = await post(`tool/${tool.name}`, params);
				if (!answer.ok) throw new Error(answer.text);
				return { content: [{ type: "text", text: answer.text }], details: undefined, terminate: answer.end };
			},
		});
	}
}
