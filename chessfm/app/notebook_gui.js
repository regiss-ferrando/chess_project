// Isolate the original GUI's styles and SVG definitions from notebook themes
// and other views. Only the transport differs from the standalone browser GUI.
export function render({ model, el }) {
  const viewId = Array.from(crypto.getRandomValues(new Uint32Array(4))).join("-") + ":";
  const frame = document.createElement("iframe");
  frame.title = "Chess Foundation Labs — Human vs Agent";
  frame.setAttribute("sandbox", "allow-scripts");
  frame.style.cssText = "display:block;width:100%;height:800px;border:0";

  function post(message) {
    frame.contentWindow?.postMessage({ channel: "chessfm", ...message }, "*");
  }

  function snapshot() {
    post({ type: "snapshot", state: model.get("snapshot") });
  }

  function receive(event) {
    if (event.source !== frame.contentWindow || event.data?.channel !== "chessfm") return;
    const message = event.data;
    if (message.type === "resize" && Number.isFinite(message.height)) {
      frame.style.height = `${Math.max(1, Math.min(message.height, 4000))}px`;
    }
    if (message.type !== "request") return;
    if (message.path === "/state" || model.get("snapshot").closed) {
      post({ type: "response", request_id: message.request_id, state: model.get("snapshot") });
    } else {
      model.send({ type: "action", path: message.path, payload: message.payload,
        revision: message.revision, request_id: viewId + message.request_id });
    }
  }

  function response(message) {
    if (message.type === "response" && typeof message.request_id === "string" &&
        message.request_id.startsWith(viewId)) {
      post({ ...message, request_id: Number(message.request_id.slice(viewId.length)) });
    }
  }

  window.addEventListener("message", receive);
  model.on("change:snapshot", snapshot);
  model.on("msg:custom", response);
  frame.addEventListener("load", snapshot);
  frame.srcdoc = model.get("page");
  el.append(frame);

  return () => {
    window.removeEventListener("message", receive);
    model.off("change:snapshot", snapshot);
    model.off("msg:custom", response);
    frame.removeEventListener("load", snapshot);
    frame.remove();
  };
}

export default { render };
