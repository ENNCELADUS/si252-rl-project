// Connects pi to the Python runner (team.py). The runner owns the money limit, the tools
// of the team and the log. TEAM_SPEC is a file with the address, the model and the tools.
import { readFileSync } from "node:fs";
import { request } from "node:http";
import { relative, resolve } from "node:path";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { streamSimple } from "@earendil-works/pi-ai/compat";
import { Type } from "typebox";

export default function (pi: ExtensionAPI) {
	const spec = JSON.parse(readFileSync(process.env.TEAM_SPEC!, "utf8"));
	// Not fetch: it stops after 5 minutes, and the lead can wait longer for its workers.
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
			next.tool_choice = { type: "function", function: { name: answer.only } };
			next.reasoning = { effort: "none" }; // a worker can think in circles until its limit
			next.messages = [...next.messages, { role: "user", content: `Your last turn: use the tool ${answer.only} now.` }];
		}
		return next;
	});
	pi.on("message_end", async (event) => {
		const m = event.message;
		if (m.role !== "assistant") return;
		const text = m.content.map((part) => (part.type === "text" ? part.text : "")).join("");
		await post("usage", { usage: m.usage, reason: m.stopReason, error: m.errorMessage, text });
	});

	// The tools of pi can use only the folder of the agent, as bash does.
	pi.on("tool_call", async (event, ctx) => {
		const path = (event.input as { path?: string }).path;
		if (path !== undefined && /^(\.\.|\/)/.test(relative(ctx.cwd, resolve(ctx.cwd, path))))
			return { block: true, reason: "you can only use files in your folder" };
	});

	for (const tool of spec.tools) {
		pi.registerTool({
			name: tool.name,
			label: tool.name,
			executionMode: "sequential", // save and submit in one answer must keep their order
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
