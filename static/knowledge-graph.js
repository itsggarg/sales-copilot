(() => {
  const modal = document.getElementById("knowledge-graph-modal");
  const launchButton = document.getElementById("knowledge-graph-button");
  if (!modal || !launchButton) return;

  const canvas = document.getElementById("graph-canvas");
  const stage = document.getElementById("graph-stage");
  const context = canvas.getContext("2d");
  if (!context) return;
  const closeButton = document.getElementById("graph-close");
  const refreshButton = document.getElementById("graph-refresh");
  const searchInput = document.getElementById("graph-search");
  const statusLabel = document.getElementById("graph-live-status");
  const statsLabel = document.getElementById("graph-stats");
  const emptyLabel = document.getElementById("graph-empty");
  const tooltip = document.getElementById("graph-tooltip");
  const detailsEmpty = document.getElementById("graph-details-empty");
  const detailsContent = document.getElementById("graph-details-content");
  const announcement = document.getElementById("graph-announcement");
  const filterInputs = [...modal.querySelectorAll(".graph-filters input")];
  const backgroundRegions = [
    document.querySelector(".sidebar"),
    document.querySelector(".chat-main"),
    launchButton,
  ].filter(Boolean);
  const pollIntervalMs = 5000;
  const colors = {
    account: "#6658d9",
    opportunity: "#249a73",
    contact: "#3584d8",
    email: "#db8a28",
    meeting: "#c45891",
    entity: "#7d8798",
  };
  const radii = { account: 13, opportunity: 10, contact: 8, email: 6, meeting: 7, entity: 7 };
  const state = {
    open: false,
    loading: false,
    nodes: [],
    nodeById: new Map(),
    edges: [],
    adjacency: new Map(),
    version: null,
    builtAt: null,
    selected: null,
    hovered: null,
    query: "",
    visibleTypes: new Set(filterInputs.map((input) => input.value)),
    transform: { x: 0, y: 0, scale: 1 },
    width: 0,
    height: 0,
    pointer: null,
    pollTimer: null,
    abortController: null,
    drawFrame: null,
    hasFit: false,
  };

  function colorFor(node) {
    return colors[node.type] || colors.entity;
  }

  function radiusFor(node) {
    return radii[node.type] || radii.entity;
  }

  function visibleNodes() {
    return state.nodes.filter((node) => state.visibleTypes.has(node.type));
  }

  function normalizedSearchText(node) {
    return [node.id, node.name, ...(node.aliases || [])].join(" ").toLocaleLowerCase();
  }

  function searchMatches() {
    if (!state.query) return [];
    return visibleNodes().filter((node) => normalizedSearchText(node).includes(state.query));
  }

  function requestDraw() {
    if (state.drawFrame !== null) return;
    state.drawFrame = requestAnimationFrame(() => {
      state.drawFrame = null;
      draw();
    });
  }

  function resizeCanvas() {
    const bounds = stage.getBoundingClientRect();
    if (!bounds.width || !bounds.height) return;
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    state.width = bounds.width;
    state.height = bounds.height;
    canvas.width = Math.round(bounds.width * ratio);
    canvas.height = Math.round(bounds.height * ratio);
    requestDraw();
  }

  function screenToWorld(clientX, clientY) {
    const bounds = canvas.getBoundingClientRect();
    return {
      x: (clientX - bounds.left - state.transform.x) / state.transform.scale,
      y: (clientY - bounds.top - state.transform.y) / state.transform.scale,
    };
  }

  function nodeAt(clientX, clientY) {
    const point = screenToWorld(clientX, clientY);
    const nodes = visibleNodes();
    for (let index = nodes.length - 1; index >= 0; index -= 1) {
      const node = nodes[index];
      const tolerance = radiusFor(node) + 6 / state.transform.scale;
      if (Math.hypot(point.x - node.x, point.y - node.y) <= tolerance) return node;
    }
    return null;
  }

  function announce(text) {
    announcement.textContent = text;
  }

  function setStatus(text, kind = "") {
    statusLabel.classList.toggle("is-live", kind === "live");
    statusLabel.classList.toggle("is-error", kind === "error");
    const dot = statusLabel.querySelector("span");
    statusLabel.replaceChildren(dot, document.createTextNode(` ${text}`));
    if (kind === "error") announce(text);
  }

  function updateStats() {
    const visible = visibleNodes();
    const visibleIds = new Set(visible.map((node) => node.id));
    const visibleEdgeCount = state.edges.filter(
      (edge) => visibleIds.has(edge.source) && visibleIds.has(edge.target),
    ).length;
    const matches = searchMatches().length;
    const searchText = state.query ? ` · ${matches} search match${matches === 1 ? "" : "es"}` : "";
    statsLabel.textContent = `${visible.length} of ${state.nodes.length} nodes · ${visibleEdgeCount} relationships${searchText}`;
    statsLabel.title = state.builtAt ? `Graph built ${state.builtAt}` : "";

    if (!state.nodes.length) {
      emptyLabel.textContent = state.loading
        ? "Loading the knowledge graph…"
        : "No graph data yet.\nRun ‘python main.py refresh’ to build the knowledge graph.";
      emptyLabel.hidden = false;
    } else if (!visible.length) {
      emptyLabel.textContent = "No nodes are enabled. Select a node type above.";
      emptyLabel.hidden = false;
    } else {
      emptyLabel.hidden = true;
    }
  }

  function draw() {
    if (!state.width || !state.height) return;
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, state.width, state.height);
    const { x, y, scale } = state.transform;
    context.setTransform(ratio * scale, 0, 0, ratio * scale, ratio * x, ratio * y);

    const nodes = visibleNodes();
    const visibleIds = new Set(nodes.map((node) => node.id));
    const matches = new Set(searchMatches().map((node) => node.id));
    const selectedId = state.selected?.id;
    const hoveredId = state.hovered?.id;
    const connectedToSelection = new Set();
    if (selectedId) {
      for (const edge of state.adjacency.get(selectedId) || []) {
        connectedToSelection.add(edge.source === selectedId ? edge.target : edge.source);
      }
    }

    for (const edge of state.edges) {
      if (!visibleIds.has(edge.source) || !visibleIds.has(edge.target)) continue;
      const source = state.nodeById.get(edge.source);
      const target = state.nodeById.get(edge.target);
      if (!source || !target) continue;
      const highlighted = selectedId && (edge.source === selectedId || edge.target === selectedId);
      context.beginPath();
      context.moveTo(source.x, source.y);
      context.lineTo(target.x, target.y);
      context.strokeStyle = highlighted ? "rgba(85,72,217,.62)" : "rgba(103,113,137,.19)";
      context.lineWidth = highlighted ? 1.7 / scale : 1 / scale;
      context.stroke();
    }

    for (const node of nodes) {
      const selected = node.id === selectedId;
      const hovered = node.id === hoveredId;
      const matched = matches.has(node.id);
      const dimmed = (state.query && !matched) || (selectedId && !selected && !connectedToSelection.has(node.id));
      const radius = radiusFor(node);
      context.globalAlpha = dimmed ? 0.24 : 1;
      context.beginPath();
      context.arc(node.x, node.y, radius + ((selected || hovered) ? 2 / scale : 0), 0, Math.PI * 2);
      context.fillStyle = colorFor(node);
      context.fill();
      context.lineWidth = (selected ? 3 : matched ? 2.5 : 1.5) / scale;
      context.strokeStyle = selected ? "#31268d" : matched ? "#e0a429" : "rgba(255,255,255,.95)";
      context.stroke();
    }
    context.globalAlpha = 1;

    for (const node of nodes) {
      const emphasized = node.id === selectedId || node.id === hoveredId || matches.has(node.id);
      const showTypeLabel = (node.type === "account" && scale >= 0.25)
        || (["opportunity", "contact"].includes(node.type) && scale >= 0.65)
        || scale >= 1.15;
      if (!emphasized && !showTypeLabel) continue;
      const fontSize = emphasized ? Math.min(14, 11 / scale) : 10;
      context.font = `${emphasized ? 650 : 550} ${fontSize}px Inter, system-ui, sans-serif`;
      context.textAlign = "center";
      context.textBaseline = "top";
      const label = String(node.name || node.id);
      const maxWidth = emphasized ? 240 / scale : 130;
      const measured = context.measureText(label).width;
      context.fillStyle = "rgba(248,249,252,.82)";
      if (emphasized && measured > 0) {
        context.fillRect(node.x - Math.min(measured, maxWidth) / 2 - 3, node.y + radiusFor(node) + 5, Math.min(measured, maxWidth) + 6, fontSize + 5);
      }
      context.fillStyle = emphasized ? "#252d3d" : "#5c6678";
      const clipped = measured > maxWidth ? `${label.slice(0, Math.max(8, Math.floor(label.length * maxWidth / measured) - 1))}…` : label;
      context.fillText(clipped, node.x, node.y + radiusFor(node) + 7, maxWidth);
    }
    updateStats();
  }

  function accountFor(node) {
    if (node.type === "account") return node.id;
    const ownAccount = node.attributes?.account_id;
    if (ownAccount && state.nodeById.has(ownAccount)) return ownAccount;
    const directAccounts = (state.adjacency.get(node.id) || [])
      .map((edge) => state.nodeById.get(edge.source === node.id ? edge.target : edge.source))
      .filter((neighbor) => neighbor?.type === "account")
      .map((neighbor) => neighbor.id)
      .sort();
    if (directAccounts.length) return directAccounts[0];
    const linkedAccount = (state.adjacency.get(node.id) || [])
      .map((edge) => state.nodeById.get(edge.source === node.id ? edge.target : edge.source))
      .map((neighbor) => neighbor?.attributes?.account_id)
      .find((accountId) => accountId && state.nodeById.has(accountId));
    return linkedAccount || "unassigned";
  }

  function layoutGraph(previousPositions = null) {
    state.nodeById = new Map(state.nodes.map((node) => [node.id, node]));
    state.adjacency = new Map(state.nodes.map((node) => [node.id, []]));
    for (const edge of state.edges) {
      if (!state.nodeById.has(edge.source) || !state.nodeById.has(edge.target)) continue;
      state.adjacency.get(edge.source).push(edge);
      state.adjacency.get(edge.target).push(edge);
    }

    const groups = new Map();
    for (const node of state.nodes) {
      if (node.type === "account") continue;
      const accountId = accountFor(node);
      if (!groups.has(accountId)) groups.set(accountId, []);
      groups.get(accountId).push(node);
    }
    const accounts = state.nodes.filter((node) => node.type === "account");
    const hasUnassigned = groups.has("unassigned");
    const clusterCount = accounts.length + (hasUnassigned ? 1 : 0);
    const columns = Math.max(1, Math.ceil(Math.sqrt(clusterCount)));
    const spacing = 330;
    const typeOffset = { opportunity: 0, contact: 1.2, meeting: 2.4, email: 3.6, entity: 4.8 };

    function positionCluster(account, clusterNodes, clusterIndex) {
      const column = clusterIndex % columns;
      const row = Math.floor(clusterIndex / columns);
      const centerX = (column - (columns - 1) / 2) * spacing;
      const centerY = row * spacing;
      if (account) {
        account.x = centerX;
        account.y = centerY;
      }
      const byType = new Map();
      for (const node of clusterNodes) {
        if (!byType.has(node.type)) byType.set(node.type, []);
        byType.get(node.type).push(node);
      }
      for (const [type, nodes] of byType) {
        nodes.sort((left, right) => left.id.localeCompare(right.id));
        nodes.forEach((node, index) => {
          const ring = Math.floor(index / 12);
          const radius = 65 + ring * 43 + (type === "email" ? 25 : 0);
          const angle = index * 2.399963 + (typeOffset[type] || 0);
          node.x = centerX + Math.cos(angle) * radius;
          node.y = centerY + Math.sin(angle) * radius;
        });
      }
    }

    accounts.forEach((account, index) => positionCluster(account, groups.get(account.id) || [], index));
    if (hasUnassigned) positionCluster(null, groups.get("unassigned"), accounts.length);

    if (previousPositions) {
      for (const node of state.nodes) {
        const old = previousPositions.get(node.id);
        if (old && Number.isFinite(old.x) && Number.isFinite(old.y)) {
          node.x = old.x;
          node.y = old.y;
        }
      }
    }
  }

  function fitGraph() {
    const nodes = visibleNodes();
    if (!nodes.length || !state.width || !state.height) return;
    const minX = Math.min(...nodes.map((node) => node.x - radiusFor(node)));
    const maxX = Math.max(...nodes.map((node) => node.x + radiusFor(node)));
    const minY = Math.min(...nodes.map((node) => node.y - radiusFor(node)));
    const maxY = Math.max(...nodes.map((node) => node.y + radiusFor(node)));
    const padding = 65;
    const scale = Math.max(0.08, Math.min(1.25,
      (state.width - padding * 2) / Math.max(1, maxX - minX),
      (state.height - padding * 2) / Math.max(1, maxY - minY),
    ));
    state.transform.scale = scale;
    state.transform.x = state.width / 2 - ((minX + maxX) / 2) * scale;
    state.transform.y = state.height / 2 - ((minY + maxY) / 2) * scale;
    state.hasFit = true;
    requestDraw();
  }

  function zoomAt(factor, screenX = state.width / 2, screenY = state.height / 2) {
    const oldScale = state.transform.scale;
    const scale = Math.max(0.06, Math.min(4, oldScale * factor));
    const worldX = (screenX - state.transform.x) / oldScale;
    const worldY = (screenY - state.transform.y) / oldScale;
    state.transform.scale = scale;
    state.transform.x = screenX - worldX * scale;
    state.transform.y = screenY - worldY * scale;
    requestDraw();
  }

  function centerNode(node) {
    state.transform.scale = Math.max(state.transform.scale, 0.9);
    state.transform.x = state.width / 2 - node.x * state.transform.scale;
    state.transform.y = state.height / 2 - node.y * state.transform.scale;
    requestDraw();
  }

  function clearDetails() {
    state.selected = null;
    detailsEmpty.hidden = false;
    detailsContent.hidden = true;
  }

  function formatValue(value) {
    if (value === null || value === undefined || value === "") return "—";
    if (Array.isArray(value)) return value.join(", ");
    if (typeof value === "object") return JSON.stringify(value);
    return String(value);
  }

  function selectNode(node, shouldCenter = false) {
    if (!node) return;
    state.selected = node;
    detailsEmpty.hidden = true;
    detailsContent.hidden = false;
    document.getElementById("graph-detail-type").textContent = node.type;
    document.getElementById("graph-detail-type").style.color = colorFor(node);
    document.getElementById("graph-detail-type").style.background = `${colorFor(node)}18`;
    document.getElementById("graph-detail-name").textContent = node.name || node.id;
    document.getElementById("graph-detail-id").textContent = node.id;

    const attributes = document.getElementById("graph-detail-attributes");
    attributes.replaceChildren();
    const entries = Object.entries(node.attributes || {}).filter(([key]) => key !== "internal");
    if (node.aliases?.length) entries.unshift(["aliases", node.aliases]);
    if (!entries.length) {
      const row = document.createElement("div");
      const term = document.createElement("dt");
      const definition = document.createElement("dd");
      term.textContent = "Properties";
      definition.textContent = "No additional properties";
      row.append(term, definition);
      attributes.append(row);
    }
    for (const [key, value] of entries) {
      const row = document.createElement("div");
      const term = document.createElement("dt");
      const definition = document.createElement("dd");
      term.textContent = key.replaceAll("_", " ");
      definition.textContent = formatValue(value);
      row.append(term, definition);
      attributes.append(row);
    }

    const relationships = document.getElementById("graph-relationships");
    relationships.replaceChildren();
    const direct = [...(state.adjacency.get(node.id) || [])].sort((left, right) => left.relation.localeCompare(right.relation));
    document.getElementById("graph-relationship-count").textContent = `(${direct.length})`;
    for (const edge of direct.slice(0, 50)) {
      const outgoing = edge.source === node.id;
      const neighbor = state.nodeById.get(outgoing ? edge.target : edge.source);
      if (!neighbor) continue;
      const button = document.createElement("button");
      button.type = "button";
      button.className = "graph-relationship";
      const relation = document.createElement("span");
      relation.textContent = `${outgoing ? "→" : "←"} ${edge.relation.replaceAll("_", " ")}`;
      const name = document.createElement("strong");
      name.textContent = `${neighbor.name || neighbor.id} · ${neighbor.type}`;
      button.append(relation, name);
      button.addEventListener("click", () => {
        if (!state.visibleTypes.has(neighbor.type)) {
          state.visibleTypes.add(neighbor.type);
          const input = filterInputs.find((item) => item.value === neighbor.type);
          if (input) input.checked = true;
        }
        selectNode(neighbor, true);
        document.getElementById("graph-detail-name").focus();
      });
      relationships.append(button);
    }
    if (direct.length > 50) {
      const more = document.createElement("p");
      more.textContent = `Showing 50 of ${direct.length} direct relationships.`;
      relationships.append(more);
    }
    if (!direct.length) {
      const none = document.createElement("p");
      none.textContent = "No direct relationships.";
      relationships.append(none);
    }
    if (shouldCenter) centerNode(node);
    requestDraw();
  }

  function updateTooltip(node, event) {
    state.hovered = node;
    canvas.style.cursor = node ? "grab" : "move";
    if (!node) {
      tooltip.hidden = true;
      requestDraw();
      return;
    }
    tooltip.replaceChildren();
    const name = document.createElement("strong");
    name.textContent = node.name || node.id;
    const type = document.createElement("span");
    type.textContent = `${node.type} · ${node.id}`;
    tooltip.append(name, type);
    const bounds = stage.getBoundingClientRect();
    tooltip.style.left = `${Math.min(event.clientX - bounds.left + 13, bounds.width - 270)}px`;
    tooltip.style.top = `${Math.min(event.clientY - bounds.top + 13, bounds.height - 60)}px`;
    tooltip.hidden = false;
    requestDraw();
  }

  function applyGraph(payload) {
    if (state.pointer) {
      if (canvas.hasPointerCapture(state.pointer.id)) canvas.releasePointerCapture(state.pointer.id);
      state.pointer = null;
      canvas.style.cursor = "move";
    }
    announce(state.version ? "Knowledge graph updated." : "Knowledge graph loaded.");
    const hadGraph = state.nodes.length > 0;
    const previousPositions = new Map(state.nodes.map((node) => [node.id, { x: node.x, y: node.y }]));
    state.nodes = payload.nodes.map((node) => ({ ...node, id: String(node.id), type: String(node.type || "entity") }));
    state.edges = payload.edges.map((edge) => ({
      source: String(edge.source),
      target: String(edge.target),
      relation: String(edge.relation || "related_to"),
    }));
    state.version = payload.version;
    state.builtAt = payload.built_at || null;
    layoutGraph(hadGraph ? previousPositions : null);
    if (state.selected) {
      const replacement = state.nodeById.get(state.selected.id);
      if (replacement) selectNode(replacement);
      else clearDetails();
    }
    state.hovered = null;
    tooltip.hidden = true;
    requestAnimationFrame(() => {
      resizeCanvas();
      if (!state.hasFit || !hadGraph) fitGraph();
      else requestDraw();
    });
  }

  function schedulePoll() {
    clearTimeout(state.pollTimer);
    if (state.open) state.pollTimer = setTimeout(() => loadGraph(), pollIntervalMs);
  }

  async function loadGraph(manual = false) {
    if (!state.open || state.loading) return;
    state.loading = true;
    refreshButton.disabled = true;
    state.abortController = typeof AbortController === "function" ? new AbortController() : null;
    if (!state.nodes.length || manual) setStatus(manual ? "Refreshing" : "Connecting");
    updateStats();
    try {
      const response = await fetch(modal.dataset.graphUrl, {
        headers: { Accept: "application/json" },
        cache: "no-cache",
        signal: state.abortController?.signal,
      });
      if (response.status === 401) {
        const authentication = await response.json();
        state.open = false;
        clearTimeout(state.pollTimer);
        setStatus("Session expired", "error");
        window.location.assign(authentication.login_url || "/login");
        return;
      }
      if (response.redirected) {
        state.open = false;
        clearTimeout(state.pollTimer);
        window.location.assign(response.url);
        return;
      }
      if (!response.ok) throw new Error(`Graph request failed (${response.status})`);
      const payload = await response.json();
      if (!Array.isArray(payload.nodes) || !Array.isArray(payload.edges)) {
        throw new Error("Graph response is invalid");
      }
      if (payload.version !== state.version) applyGraph(payload);
      setStatus(`Live · updated ${new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" })}`, "live");
      updateStats();
    } catch (error) {
      if (error.name !== "AbortError" && state.open) {
        setStatus("Connection issue · retrying", "error");
        updateStats();
      }
    } finally {
      state.loading = false;
      refreshButton.disabled = false;
      schedulePoll();
    }
  }

  function openGraph() {
    if (state.open) return;
    state.open = true;
    modal.hidden = false;
    document.body.style.overflow = "hidden";
    backgroundRegions.forEach((region) => { region.inert = true; });
    setStatus("Connecting");
    resizeCanvas();
    if (state.nodes.length && !state.hasFit) requestAnimationFrame(fitGraph);
    closeButton.focus();
    loadGraph();
  }

  function closeGraph() {
    if (!state.open) return;
    state.open = false;
    clearTimeout(state.pollTimer);
    state.abortController?.abort();
    modal.hidden = true;
    document.body.style.overflow = "";
    backgroundRegions.forEach((region) => { region.inert = false; });
    tooltip.hidden = true;
    launchButton.focus();
  }

  launchButton.addEventListener("click", openGraph);
  closeButton.addEventListener("click", closeGraph);
  modal.addEventListener("pointerdown", (event) => {
    if (event.target === modal) closeGraph();
  });
  refreshButton.addEventListener("click", () => loadGraph(true));
  document.getElementById("graph-zoom-in").addEventListener("click", () => zoomAt(1.25));
  document.getElementById("graph-zoom-out").addEventListener("click", () => zoomAt(0.8));
  document.getElementById("graph-fit").addEventListener("click", fitGraph);

  for (const input of filterInputs) {
    input.addEventListener("change", () => {
      if (input.checked) state.visibleTypes.add(input.value);
      else state.visibleTypes.delete(input.value);
      if (state.selected && !state.visibleTypes.has(state.selected.type)) clearDetails();
      requestDraw();
    });
  }

  searchInput.addEventListener("input", () => {
    state.query = searchInput.value.trim().toLocaleLowerCase();
    requestDraw();
  });
  searchInput.addEventListener("keydown", (event) => {
    if (event.key !== "Enter") return;
    event.preventDefault();
    const match = searchMatches()[0];
    if (match) selectNode(match, true);
  });

  canvas.addEventListener("pointerdown", (event) => {
    if (event.button !== 0) return;
    event.preventDefault();
    canvas.focus();
    const node = nodeAt(event.clientX, event.clientY);
    state.pointer = {
      id: event.pointerId,
      node,
      x: event.clientX,
      y: event.clientY,
      moved: false,
    };
    canvas.setPointerCapture(event.pointerId);
    canvas.style.cursor = "grabbing";
    tooltip.hidden = true;
  });
  canvas.addEventListener("pointermove", (event) => {
    if (!state.pointer) {
      updateTooltip(nodeAt(event.clientX, event.clientY), event);
      return;
    }
    const pointer = state.pointer;
    const deltaX = event.clientX - pointer.x;
    const deltaY = event.clientY - pointer.y;
    if (Math.abs(deltaX) + Math.abs(deltaY) > 1) pointer.moved = true;
    if (pointer.node) {
      pointer.node.x += deltaX / state.transform.scale;
      pointer.node.y += deltaY / state.transform.scale;
    } else {
      state.transform.x += deltaX;
      state.transform.y += deltaY;
    }
    pointer.x = event.clientX;
    pointer.y = event.clientY;
    requestDraw();
  });

  function endPointer(event) {
    if (!state.pointer || state.pointer.id !== event.pointerId) return;
    if (state.pointer.node && !state.pointer.moved) selectNode(state.pointer.node);
    state.pointer = null;
    state.hovered = null;
    canvas.style.cursor = "move";
    if (canvas.hasPointerCapture(event.pointerId)) canvas.releasePointerCapture(event.pointerId);
    requestDraw();
  }
  canvas.addEventListener("pointerup", endPointer);
  canvas.addEventListener("pointercancel", endPointer);
  canvas.addEventListener("pointerleave", () => {
    if (!state.pointer) {
      state.hovered = null;
      tooltip.hidden = true;
      requestDraw();
    }
  });
  canvas.addEventListener("wheel", (event) => {
    event.preventDefault();
    const bounds = canvas.getBoundingClientRect();
    zoomAt(Math.exp(-event.deltaY * 0.001), event.clientX - bounds.left, event.clientY - bounds.top);
  }, { passive: false });
  canvas.addEventListener("dblclick", (event) => {
    const node = nodeAt(event.clientX, event.clientY);
    if (node) selectNode(node, true);
    else fitGraph();
  });
  canvas.addEventListener("keydown", (event) => {
    const panAmount = 35;
    if (event.key === "+" || event.key === "=") zoomAt(1.25);
    else if (event.key === "-") zoomAt(0.8);
    else if (event.key === "0") fitGraph();
    else if (event.key === "ArrowLeft") state.transform.x += panAmount;
    else if (event.key === "ArrowRight") state.transform.x -= panAmount;
    else if (event.key === "ArrowUp") state.transform.y += panAmount;
    else if (event.key === "ArrowDown") state.transform.y -= panAmount;
    else return;
    event.preventDefault();
    requestDraw();
  });

  document.addEventListener("keydown", (event) => {
    if (!state.open) return;
    if (event.key === "Escape") {
      event.preventDefault();
      closeGraph();
      return;
    }
    if (event.key !== "Tab") return;
    const focusable = [...modal.querySelectorAll("button, input, canvas[tabindex]")]
      .filter((element) => !element.disabled && element.getClientRects().length);
    const first = focusable[0];
    const last = focusable[focusable.length - 1];
    if (!modal.contains(document.activeElement)) {
      event.preventDefault();
      (event.shiftKey ? last : first).focus();
    } else if (event.shiftKey && document.activeElement === first) {
      event.preventDefault();
      last.focus();
    } else if (!event.shiftKey && document.activeElement === last) {
      event.preventDefault();
      first.focus();
    }
  });
  document.addEventListener("visibilitychange", () => {
    if (state.open && document.visibilityState === "visible") loadGraph();
  });

  if (typeof ResizeObserver === "function") {
    const resizeObserver = new ResizeObserver(() => resizeCanvas());
    resizeObserver.observe(stage);
  } else {
    window.addEventListener("resize", resizeCanvas);
  }
})();
