// Connects pi to the Python runner (team.py). The runner owns the money limit, the tools
// of the team and the log. TEAM_SPEC is a file with the address, the model and the tools.
import { lstatSync, readFileSync, realpathSync } from "node:fs";
import { request } from "node:http";
import { basename, dirname, join, relative, resolve } from "node:path";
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
		// The runner knows the tokens of the model's own answers, so count only other text.
		const bytes = (value: unknown) => Buffer.byteLength(JSON.stringify(value));
		const own = ((payload.messages ?? payload.input) as any[]).filter(
			(item) => item.role === "assistant" || ["reasoning", "function_call"].includes(item.type),
		);
		const answer = await post("request", { size: bytes(payload) - bytes(own) });
		if (answer.stop) ctx.abort();
		const limit = spec.model.api === "openai-responses" ? "max_output_tokens" : "max_tokens";
		const next = { ...payload, ...spec.extra, [limit]: Math.max(answer.max_tokens ?? 0, 16) } as any;
		// The two APIs have different forms for a tool and for a message.
		const name = (tool: any) => tool.function?.name ?? tool.name;
		if (answer.hide) next.tools = next.tools.filter((tool: any) => !answer.hide.includes(name(tool)));
		if (answer.only) {
			next.tools = next.tools.filter((tool: any) => answer.only.includes(name(tool)));
			const one = answer.only.length === 1 && !answer.think;
			next.tool_choice = one ? { type: "function", function: { name: answer.only[0] } } : "required";
		}
		if (answer.text) {
			const content = next.messages ? answer.text : [{ type: "input_text", text: answer.text }];
			const list = next.messages ? "messages" : "input";
			next[list] = [...next[list], { role: "user", content }];
		}
		// A model can think in circles until its limit.
		if (answer.budget) next.reasoning = { max_tokens: answer.budget };
		if (!answer.think && next.messages) next.reasoning = { effort: "none" };
		return next;
	});
	pi.on("message_end", async (event) => {
		const m = event.message;
		if (m.role !== "assistant") return;
		const text = m.content.map((part) => (part.type === "text" ? part.text : "")).join("");
		await post("usage", { usage: m.usage, reason: m.stopReason, error: m.errorMessage, text });
	});

	// The tools of pi can use only the folder of the agent, as bash does. A link counts as
	// its target, and a link without a target is never allowed.
	const real = (path: string): string => {
		if (!lstatSync(path, { throwIfNoEntry: false })) return join(real(dirname(path)), basename(path));
		try {
			return realpathSync(path);
		} catch {
			return "/";
		}
	};
	pi.on("tool_call", async (event, ctx) => {
		const path = (event.input as { path?: string }).path;
		if (["read", "write", "edit"].includes(event.toolName) && !path?.trim())
			return { block: true, reason: 'give a file in path, for example "test.cpp"' };
		if (path === undefined) return;
		const place = relative(real(ctx.cwd), real(resolve(ctx.cwd, path)));
		if (/^(~|file:)/.test(path) || /^(\.\.|\/)/.test(place)) // pi expands the first two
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
