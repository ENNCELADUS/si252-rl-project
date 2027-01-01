// Connects pi to the Python runner (team.py). The runner owns the money limit, the tools
// of the team and the log. TEAM_SPEC is a file with the address, the model and the tools.
import { readFileSync } from "node:fs";
import { request } from "node:http";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { streamSimple } from "@earendil-works/pi-ai/compat";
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

	// The gateways of the school have their own routes, so the address is fixed here.
	const route: typeof fetch = (_input, init) => fetch(spec.address, init);
	pi.registerProvider("team", {
		baseUrl: spec.address,
		apiKey: "$TEAM_API_KEY",
		api: spec.model.api,
		streamSimple: (model, context, options) => streamSimple(model, context, { ...options, fetch: route }),
		models: [spec.model],
	});

	// The runner allows each call, and lowers its token limit to the money that is left.
	pi.on("before_provider_request", async (event, ctx) => {
		const payload = event.payload as Record<string, any>;
		// The runner knows the tokens of the model's own answers, so count only other text.
		const bytes = (value: unknown) => Buffer.byteLength(JSON.stringify(value));
		const list = payload.messages ? "messages" : "input"; // the two APIs
		const own = payload[list].filter(
			(item: any) => item.role === "assistant" || ["reasoning", "function_call"].includes(item.type),
		);
		const answer = await post("request", { size: bytes(payload) - bytes(own) });
		if (answer.stop) ctx.abort();
		const limit = payload.messages ? "max_tokens" : "max_output_tokens";
		const next = { ...payload, ...spec.extra, [limit]: Math.max(answer.max_tokens ?? 0, 16) } as any;
		if (answer.only && payload.messages) {
			next.tools = next.tools.filter((tool: any) => answer.only.includes(tool.function.name));
			next.tool_choice = "required";
		} else if (answer.only) {
			// Another list of tools would empty the cache of GPT, and it pays its whole history again.
			const tools = answer.only.map((name: string) => ({ type: "function", name }));
			next.tool_choice = { type: "allowed_tools", mode: "required", tools };
		}
		if (answer.text) {
			const content = payload.messages ? answer.text : [{ type: "input_text", text: answer.text }];
			next[list] = [...next[list], { role: "user", content }];
		}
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
