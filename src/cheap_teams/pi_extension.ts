// Connects pi to the Python runner (team.py). The runner owns the money limit, the tools
// of the team and the log. TEAM_SPEC is a file with the address, the model and the tools.
import { readFileSync } from "node:fs";
import { request } from "node:http";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { streamSimple } from "@earendil-works/pi-ai/compat";
import { Type } from "typebox";

export default function (pi: ExtensionAPI) {
	const spec = JSON.parse(readFileSync(process.env.TEAM_SPEC!, "utf8"));
	// Not fetch: it stops after 5 minutes, and the lead can wait longer for its workers.
	const post = (path: string, body: unknown) =>
		new Promise<any>((resolve, reject) => {
			const call = request(spec.url + path, { method: "POST" }, (response) => {
				let text = "";
				response.setEncoding("utf8").on("data", (part) => (text += part));
				response.on("end", () =>
					response.statusCode === 200 ? resolve(JSON.parse(text)) : reject(new Error(`the runner failed at ${path}`)),
				);
			});
			call.on("error", reject).end(JSON.stringify(body));
		});

	// The school gateway has its own routes, so the address is fixed here.
	const route: typeof fetch = (input, init) => fetch(spec.baseUrl.replace(/\/$/, "") + spec.route, init);
	pi.registerProvider("team", {
		baseUrl: spec.baseUrl,
		apiKey: "$TEAM_API_KEY",
		api: spec.model.api,
		streamSimple: (model, context, options) => streamSimple(model, context, { ...options, fetch: route }),
		models: [spec.model],
	});

	// The runner allows each call, and lowers its token limit to the money that is left.
	pi.on("before_provider_request", async (event, ctx) => {
		const payload = event.payload as Record<string, unknown>;
		const answer = await post("request", { size: JSON.stringify(payload).length });
		if (answer.stop) ctx.abort();
		const limit = spec.model.api === "openai-responses" ? "max_output_tokens" : "max_tokens";
		const next = { ...payload, ...spec.extra, [limit]: Math.max(answer.max_tokens ?? 0, 16) } as any;
		if (answer.only) {
			next.tools = next.tools.filter((tool: any) => tool.function.name === answer.only);
			next.messages = [...next.messages, { role: "user", content: `Your last turn: use the tool ${answer.only} now.` }];
		}
		return next;
	});
	pi.on("message_end", async (event) => {
		const m = event.message;
		if (m.role === "assistant") await post("usage", { usage: m.usage, reason: m.stopReason, error: m.errorMessage });
	});

	for (const tool of spec.tools) {
		pi.registerTool({
			name: tool.name,
			label: tool.name,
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
