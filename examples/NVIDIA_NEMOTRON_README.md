# NVIDIA Nemotron 3 Ultra Client for emissary

This example demonstrates how to integrate the NVIDIA Nemotron 3 Ultra model (via the OpenAI-compatible API at `https://integrate.api.nvidia.com/v1`) with `emissary`'s `AgentBuilder`.

## Features

| Feature | Description |
|---------|-------------|
| **Non-streaming chat** | Simple request/response with full thinking output |
| **Streaming with reasoning** | Real-time `reasoning_content` (thinking) + content deltas |
| **AgentBuilder integration** | Use as model callback with tool calling |
| **Stream events** | Emits reasoning as `Custom` events, content as `Messages` events |
| **Tool calling** | Full function calling support with typed arguments |

## Setup

### 1. Get API Key

1. Go to [NVIDIA NGC](https://ngc.nvidia.com/) or [NVIDIA API Catalog](https://build.nvidia.com/)
2. Generate an API key
3. Export it:

```bash
export NVIDIA_API_KEY="your-api-key-here"
```

### 2. Add Dependencies

The example requires additional dev-dependencies (already in `Cargo.toml`):

```toml
[dev-dependencies]
reqwest = { version = "0.12", features = ["json", "stream", "rustls-tls"] }
tokio-stream = "0.1"
```

### 3. Run the Example

```bash
cargo run --example nvidia_nemotron_client
```

## Code Structure

### `NvidiaClient` - Core HTTP Client

```rust
let client = NvidiaClient::new(api_key)
    .with_model("nvidia/nemotron-3-ultra-550b-a55b")
    .with_temperature(1.0)
    .with_thinking(true);  // Enable reasoning_content

// Non-streaming
let response = client.chat(request).await?;

// Streaming
let mut stream = client.chat_stream(request).await?;
while let Some(Ok((reasoning, content))) = stream.next().await {
    if let Some(r) = reasoning { print!("[thinking: {}]", r); }
    if let Some(c) = content { print!("{}", c); }
}
```

### `ModelRequest` / `AssistantReply` - AgentBuilder Types

The client works with emissary's native types:

```rust
use emissary::agent::{ModelRequest, AssistantReply, ToolCall, ToolSpec};

let request = ModelRequest {
    messages: vec![json!({"role": "user", "content": "Hello"})],
    tools: Arc::new(vec![ToolSpec::new(...)]),
};

// Returns AssistantReply with content + tool_calls
let response = client.chat(request).await?;
```

### Integration with `AgentBuilder`

```rust
let client = NvidiaClient::new(api_key);

let mut agent = AgentBuilder::new(move |request, ctx| {
    let client = client.clone();
    async move {
        let mut stream = client.chat_stream(request).await?;
        let mut accumulated = String::new();
        
        while let Some(chunk) = stream.next().await {
            match chunk {
                Ok((reasoning, content)) => {
                    // Emit reasoning as custom stream event
                    if let Some(r) = reasoning {
                        ctx.write_custom(json!({"reasoning": r})).await;
                    }
                    // Emit content as message stream event
                    if let Some(c) = content {
                        accumulated.push_str(&c);
                        ctx.write_message(json!(c), json!({"type": "delta"})).await;
                    }
                }
                Err(e) => return Err(e),
            }
        }
        Ok(AssistantReply::text(accumulated))
    }
});

// Add tools as usual
agent.add_tool(ToolSpec::new(...), |args: MyArgs, ctx| async move { ... })?;
```

## Streaming Output Example

```
▶ Demo 2: Streaming with reasoning (thinking) tokens

┌─ Streaming response ──────────────────────────────────────┐
[thinking: The user wants a comparison of GPU vs CPU for matrix multiplication. I should explain the parallel architecture advantage.]
GPUs excel at matrix multiplication because their thousands of cores perform parallel operations on large data blocks simultaneously, unlike CPUs which process sequentially with fewer cores.
└────────────────────────────────────────────────────────────┘
```

## AgentBuilder Streaming Events

When using with `runtime.stream()`, you get:

| StreamMode | Event Data |
|------------|------------|
| `Messages` | `{ "content": "delta text", "type": "delta" }` |
| `Custom` | `{ "reasoning": "thinking token" }` |
| `Values` | Full state snapshot |
| `Updates` | Node output updates |
| `Tasks` | Task lifecycle events |
| `Checkpoints` | Checkpoint snapshots |

## Configuration Options

```rust
NvidiaClient::new(api_key)
    .with_model("nvidia/nemotron-3-ultra-550b-a55b")  // Model name
    .with_base_url("https://integrate.api.nvidia.com/v1")  // API endpoint
    .with_temperature(1.0)                              // Sampling temperature
    .with_thinking(true);                               // Enable reasoning_content
```

## Using with Other OpenAI-Compatible Endpoints

The client works with any OpenAI-compatible API:

```rust
// Ollama local
NvidiaClient::new("dummy")  // API key not needed for local
    .with_base_url("http://localhost:11434/v1")
    .with_model("llama3.1:70b")

// Azure OpenAI
NvidiaClient::new(azure_key)
    .with_base_url("https://your-resource.openai.azure.com/openai/deployments/your-deployment")
    .with_model("gpt-4o")

// Together.ai, Fireworks, etc.
NvidiaClient::new(api_key)
    .with_base_url("https://api.together.xyz/v1")
    .with_model("meta-llama/Llama-3.1-70B-Instruct")
```

## Requirements

- `NVIDIA_API_KEY` environment variable
- Rust 1.85+
- Internet connection for API calls

## Production Considerations

1. **Error handling** - Add retry logic with exponential backoff
2. **Rate limiting** - Respect API rate limits
3. **Timeout** - Set request timeouts (default: none)
4. **Token limits** - Handle context window overflow
5. **Safety** - Validate/sanitize tool arguments
6. **Observability** - Add logging/tracing for requests

## Example Output

```
╔══════════════════════════════════════════════════════════════╗
║  NVIDIA Nemotron 3 Ultra - Streaming Demo                    ║
╚══════════════════════════════════════════════════════════════╝

▶ Demo 1: Non-streaming request with thinking enabled

┌─ Response ────────────────────────────────────────────────┐
│ In silicon depths where parallels run,                    │
│ A GPU computes beneath the sun.                           │
│ With threads in the thousands, it calculates fast,        │
│ Matrix multiplication? Done at last!                      │
│ The CPU sighs slow, but the GPU has won.                  │
└────────────────────────────────────────────────────────────┘

▶ Demo 2: Streaming with reasoning (thinking) tokens

┌─ Streaming response ──────────────────────────────────────┐
[thinking: The user wants a clear technical explanation...]
GPUs have thousands of cores optimized for parallel floating-point operations, making them ideal for the massive independent multiplications in matrix math. CPUs have fewer, more complex cores optimized for sequential tasks.
└────────────────────────────────────────────────────────────┘

▶ Demo 3: AgentBuilder integration with tools

┌─ Agent streaming events ──────────────────────────────────┐
[thinking: The user asked for 15 * 23. I should use the calculator tool.]
Calling calculate with expression: 15 * 23
Tool returned: 345
The result of 15 * 23 is 345.
└─ Final status: Complete
└────────────────────────────────────────────────────────────┘
```