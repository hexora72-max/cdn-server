const OWNER = "@KingPoddaModz";
const RMBG_SPACE = "https://briaai-bria-rmbg-1-4.hf.space";

export default {
  async fetch(request, env) {
    const url = new URL(request.url);

    if (request.method === "OPTIONS") {
      return new Response(null, {
        headers: corsHeaders()
      });
    }

    if (url.pathname === "/") {
      return json({
        status: true,
        owner: OWNER,
        name: "RMBG Background Remover API",
        endpoint: "/api/remove-bg?url=IMAGE_URL"
      });
    }

    if (
      url.pathname === "/api/remove-bg" &&
      ["GET", "POST"].includes(request.method)
    ) {
      return removeBackground(request, env);
    }

    return json(
      {
        status: false,
        owner: OWNER,
        error: "Endpoint not found"
      },
      404
    );
  }
};

async function removeBackground(request, env) {
  try {
    const requestUrl = new URL(request.url);

    let imageUrl = requestUrl.searchParams.get("url");

    if (!imageUrl && request.method === "POST") {
      try {
        const body = await request.json();
        imageUrl = body?.url;
      } catch {}
    }

    if (!imageUrl) {
      return json(
        {
          status: false,
          owner: OWNER,
          error: "Please provide an image url"
        },
        400
      );
    }

    try {
      imageUrl = new URL(imageUrl).toString();
    } catch {
      return json(
        {
          status: false,
          owner: OWNER,
          error: "Invalid image url"
        },
        400
      );
    }

    const result = await processImage(imageUrl, env);

    return json({
      status: true,
      owner: OWNER,
      url: result
    });

  } catch (error) {
    console.error(error);

    return json(
      {
        status: false,
        owner: OWNER,
        error: error.message || "Failed to process image"
      },
      500
    );
  }
}

async function processImage(imageUrl, env) {
  const sessionHash = randomString();

  // ------------------------------------------------
  // 1. Download source image
  // ------------------------------------------------

  const sourceResponse = await fetch(imageUrl, {
    method: "GET",
    redirect: "follow",
    headers: {
      "User-Agent":
        "Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36 " +
        "(KHTML, like Gecko) Chrome/140.0.0.0 Mobile Safari/537.36",
      "Accept":
        "image/avif,image/webp,image/apng,image/svg+xml,image/*,*/*;q=0.8"
    }
  });

  if (!sourceResponse.ok) {
    throw new Error(
      `Could not fetch the source image (${sourceResponse.status})`
    );
  }

  const contentType =
    sourceResponse.headers.get("content-type") || "image/jpeg";

  if (!contentType.toLowerCase().startsWith("image/")) {
    throw new Error(
      `Source URL did not return an image (${contentType})`
    );
  }

  const imageBuffer = await sourceResponse.arrayBuffer();

  if (!imageBuffer.byteLength) {
    throw new Error("Source image is empty");
  }

  // ------------------------------------------------
  // 2. Upload to Hugging Face Space
  // ------------------------------------------------

  const formData = new FormData();

  const blob = new Blob(
    [imageBuffer],
    {
      type: contentType
    }
  );

  formData.append(
    "files",
    blob,
    "image.jpg"
  );

  const uploadResponse = await fetch(
    `${RMBG_SPACE}/upload`,
    {
      method: "POST",
      body: formData
    }
  );

  const uploadText = await uploadResponse.text();

  if (!uploadResponse.ok) {
    throw new Error(
      `Upload failed (${uploadResponse.status}): ${uploadText.slice(0, 300)}`
    );
  }

  let uploadData;

  try {
    uploadData = JSON.parse(uploadText);
  } catch {
    throw new Error(
      "Invalid upload response from RMBG Space"
    );
  }

  let filePath = null;

  if (Array.isArray(uploadData)) {
    const item = uploadData[0];

    if (typeof item === "string") {
      filePath = item;
    } else if (item) {
      filePath =
        item.path ||
        item.name ||
        item.url;
    }
  } else if (typeof uploadData === "string") {
    filePath = uploadData;
  } else if (uploadData) {
    filePath =
      uploadData.path ||
      uploadData.name ||
      uploadData.url;
  }

  if (!filePath) {
    throw new Error(
      "RMBG Space did not return an uploaded file path"
    );
  }

  // ------------------------------------------------
  // 3. Join processing queue
  // ------------------------------------------------

  const queueResponse = await fetch(
    `${RMBG_SPACE}/queue/join`,
    {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify({
        data: [
          {
            path: filePath
          }
        ],
        fn_index: 0,
        session_hash: sessionHash
      })
    }
  );

  const queueText = await queueResponse.text();

  if (!queueResponse.ok) {
    throw new Error(
      `Queue failed (${queueResponse.status}): ${queueText.slice(0, 300)}`
    );
  }

  // ------------------------------------------------
  // 4. Wait for result
  // ------------------------------------------------

  const streamResponse = await fetch(
    `${RMBG_SPACE}/queue/data?session_hash=${encodeURIComponent(sessionHash)}`,
    {
      headers: {
        Accept: "text/event-stream"
      }
    }
  );

  if (!streamResponse.ok) {
    throw new Error(
      `Queue stream failed (${streamResponse.status})`
    );
  }

  if (!streamResponse.body) {
    throw new Error(
      "RMBG returned no event stream"
    );
  }

  const reader = streamResponse.body.getReader();
  const decoder = new TextDecoder();

  let buffer = "";
  let outputUrl = null;

  while (true) {
    const { value, done } = await reader.read();

    if (done) break;

    buffer += decoder.decode(value, {
      stream: true
    });

    const events = buffer.split("\n\n");

    buffer = events.pop() || "";

    for (const event of events) {
      const lines = event.split("\n");

      for (const line of lines) {
        if (!line.startsWith("data:")) {
          continue;
        }

        const raw = line
          .replace(/^data:\s*/, "")
          .trim();

        if (!raw) continue;

        let data;

        try {
          data = JSON.parse(raw);
        } catch {
          continue;
        }

        if (data.msg === "process_completed") {
          if (!data.success) {
            throw new Error(
              "RMBG processing failed"
            );
          }

          const output =
            data.output?.data?.[0];

          if (!output) {
            throw new Error(
              "RMBG returned no output"
            );
          }

          if (typeof output === "string") {
            outputUrl = output;
          } else {
            outputUrl =
              output.url ||
              output.path ||
              output.name;
          }

          if (
            outputUrl &&
            !outputUrl.startsWith("http")
          ) {
            if (outputUrl.startsWith("/")) {
              outputUrl =
                `${RMBG_SPACE}${outputUrl}`;
            } else {
              outputUrl =
                `${RMBG_SPACE}/${outputUrl}`;
            }
          }

          break;
        }

        if (data.msg === "process_error") {
          throw new Error(
            data.error ||
            data.output?.error ||
            "RMBG processing error"
          );
        }
      }

      if (outputUrl) break;
    }

    if (outputUrl) break;
  }

  if (!outputUrl) {
    throw new Error(
      "RMBG processing timed out"
    );
  }

  // ------------------------------------------------
  // 5. Download processed PNG
  // ------------------------------------------------

  const resultResponse = await fetch(
    outputUrl,
    {
      method: "GET"
    }
  );

  if (!resultResponse.ok) {
    throw new Error(
      `Could not download processed image (${resultResponse.status})`
    );
  }

  const resultBuffer =
    await resultResponse.arrayBuffer();

  if (!resultBuffer.byteLength) {
    throw new Error(
      "Processed image is empty"
    );
  }

  // ------------------------------------------------
  // 6. Save to Cloudflare R2
  // ------------------------------------------------

  const fileName =
    `rmbg/${Date.now()}-${randomString()}.png`;

  if (!env.RMBG_BUCKET) {
    throw new Error(
      "R2 bucket is not configured"
    );
  }

  await env.RMBG_BUCKET.put(
    fileName,
    resultBuffer,
    {
      httpMetadata: {
        contentType: "image/png",
        cacheControl: "public, max-age=3600"
      }
    }
  );

  // ------------------------------------------------
  // 7. Return public URL
  // ------------------------------------------------

  if (env.R2_PUBLIC_URL) {
    return `${env.R2_PUBLIC_URL.replace(/\/$/, "")}/${fileName}`;
  }

  return `/rmbg/${fileName}`;
}

function randomString() {
  const array = new Uint8Array(12);
  crypto.getRandomValues(array);

  return [...array]
    .map(
      x => x.toString(16).padStart(2, "0")
    )
    .join("");
}

function corsHeaders() {
  return {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods":
      "GET, POST, OPTIONS",
    "Access-Control-Allow-Headers":
      "Content-Type"
  };
}

function json(data, status = 200) {
  return new Response(
    JSON.stringify(data, null, 2),
    {
      status,
      headers: {
        "Content-Type": "application/json",
        ...corsHeaders()
      }
    }
  );
}
