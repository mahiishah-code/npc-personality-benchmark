
import "dotenv/config";
import * as z from "zod";
import { tool } from "@langchain/core/tools";
import { ChatGoogleGenerativeAI } from "@langchain/google-genai";
import { HumanMessage } from "@langchain/core/messages";

// Check API key
if (!process.env.GOOGLE_API_KEY) {
  throw new Error("Missing GOOGLE_API_KEY. Check your .env file.");
}

// ==========================================
// TOOL 1: FETCH EXTERNAL SCENARIO DATA
// ==========================================

const getScenario = tool(
  async ({ topic }, config) => {
    config?.writer?.(`\n[TOOL 1] Fetching scenario about: ${topic}\n`);

    const response = await fetch(
      "https://jsonplaceholder.typicode.com/posts/1"
    );

    if (!response.ok) {
      throw new Error(`Scenario API failed: ${response.status}`);
    }

    const data = await response.json();

    config?.writer?.("[TOOL 1] External data retrieved successfully.\n");

    return JSON.stringify({
      topic,
      source: "JSONPlaceholder external API",
      scenarioSeed: `${data.title}. ${data.body}`,
      instruction:
        "Use this information as inspiration to construct a realistic NPC scenario related to the requested topic."
    });
  },
  {
    name: "get_scenario",
    description:
      "Retrieve external data to create a scenario for testing an NPC personality.",
    schema: z.object({
      topic: z.string().describe("The topic of the NPC scenario")
    })
  }
);

// ==========================================
// TOOL 2: PERSONALITY BENCHMARKING
// ==========================================

const benchmarkPersonality = tool(
  async ({ personality, response }, config) => {
    config?.writer?.("\n[TOOL 2] Evaluating NPC personality consistency...\n");

    const indicators = {
      brave: ["brave", "protect", "fight", "risk", "courage", "danger"],
      cautious: ["careful", "avoid", "risk", "safe", "cautious", "escape"],
      friendly: ["help", "friend", "kind", "support", "together", "care"],
      aggressive: ["attack", "fight", "threat", "destroy", "angry", "strike"]
    };

    const personalityTraits = personality
      .toLowerCase()
      .split(/[\s,]+/)
      .filter(trait => indicators[trait]);

    const words = response.toLowerCase();

    const matchedIndicators = [
      ...new Set(
        personalityTraits.flatMap(trait =>
          indicators[trait].filter(word => words.includes(word))
        )
      )
    ];

    const totalIndicators = personalityTraits.reduce(
      (total, trait) => total + indicators[trait].length,
      0
    );

    const score = totalIndicators === 0
      ? null
      : Math.round(
          (matchedIndicators.length / totalIndicators) * 100
        );

    const result = {
      personality,
      npcResponse: response,
      matchedIndicators,
      consistencyScore: score,
      interpretation:
        score === null
          ? "Personality not supported by this benchmark."
          : score >= 50
            ? "Strong indicator match."
            : score >= 25
              ? "Moderate indicator match."
              : "Weak indicator match.",
      limitation:
        "This is a simple keyword-based benchmark, not a scientifically validated personality assessment."
    };

    config?.writer?.("[TOOL 2] Personality evaluation completed.\n");

    return JSON.stringify(result);
  },
  {
    name: "benchmark_personality",
    description:
      "Evaluate how consistently an NPC response reflects its assigned personality. Returns a score and matching indicators.",
    schema: z.object({
      personality: z.string().describe("The NPC's assigned personality traits"),
      response: z.string().describe("The NPC's response to the scenario")
    })
  }
);

// ==========================================
// MODEL CONFIGURATION
// ==========================================

const model = new ChatGoogleGenerativeAI({
  model: "gemini-3.8-flash",
  temperature: 0,
  apiKey: process.env.GOOGLE_API_KEY
});

const tools = [getScenario, benchmarkPersonality];

const toolMap = Object.fromEntries(
  tools.map(t => [t.name, t])
);

const modelWithTools = model.bindTools(tools);

// ==========================================
// USER REQUEST
// ==========================================

const messages = [
  new HumanMessage(`
    Conduct an NPC personality benchmark.

    The NPC has the personality: brave.

    1. Retrieve external scenario data about danger.
    2. Use the retrieved information to construct a realistic
       dangerous situation.
    3. Generate an appropriate response from the brave NPC.
    4. Use the personality benchmarking tool to evaluate
       the NPC's response.
    5. Explain the benchmark score, matching indicators,
       and weaknesses.

    You MUST use both tools.
    Do not invent benchmark results.
  `)
];

// ==========================================
// TOOL ORCHESTRATION LOOP
// ==========================================

let response = await modelWithTools.invoke(messages);
let rounds = 0;

console.log("\n========== NPC BENCHMARK ==========\n");

while (response.tool_calls?.length > 0) {
  rounds++;

  if (rounds > 5) {
    throw new Error("Maximum tool execution rounds exceeded.");
  }

  messages.push(response);

  for (const toolCall of response.tool_calls) {
    const selectedTool = toolMap[toolCall.name];

    if (!selectedTool) {
      throw new Error(`Unknown tool: ${toolCall.name}`);
    }

    console.log(`Executing: ${toolCall.name}`);

    const result = await selectedTool.invoke(toolCall, {
      writer: message => process.stdout.write(message)
    });

    messages.push(result);
  }

  response = await modelWithTools.invoke(messages);
}

// ==========================================
// STREAM FINAL LLM RESPONSE
// ==========================================

console.log("\n========== FINAL STREAMING RESPONSE ==========\n");


// ==========================================
// STREAM FINAL LLM RESPONSE
// ==========================================

console.log("\n========== FINAL STREAMING RESPONSE ==========\n");

let streamedText = "";

const stream = await modelWithTools.streamEvents(messages, {
  version: "v2"
});

for await (const event of stream) {
  if (event.event === "on_chat_model_stream") {
    const content = event.data?.chunk?.content;

    if (typeof content === "string") {
      streamedText += content;
      process.stdout.write(content);
    } else if (Array.isArray(content)) {
      for (const part of content) {
        if (part.type === "text" && part.text) {
          streamedText += part.text;
          process.stdout.write(part.text);
        }
      }
    }
  }
}

if (!streamedText.trim()) {
  console.log("\nStreaming returned no text. Checking final response...");
  const finalResponse = await modelWithTools.invoke(messages);
  console.log(finalResponse.content);
}

console.log("\n\n========== BENCHMARK COMPLETE ==========");

