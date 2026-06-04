<script>
  import { onMount } from "svelte";
  import { marked } from "marked";

  const API_BASE = "http://localhost:8000/api";

  // State variables
  let queryText = "";
  let queryMode = "general"; // 'general' or 'report'
  let isQuerying = false;
  let uploadStatus = "";
  let isUploading = false;
  
  let documents = [];
  let chatHistory = []; // list of { role: 'user'|'assistant', content: string }
  let activeMatches = []; // list of active filenames
  let citedSources = []; // list of cited labels
  let logs = ["[System] Initialized medical RAG client."];
  let metrics = null; // { latency_ms, tokens_used }

  // New configuration states
  let selectedService = "google"; // 'google', 'openai', 'anthropic'
  let serviceApiKey = "";
  let llamaParseApiKey = "";
  let customInstructions = "";

  let showServiceKey = false;
  let showLlamaKey = false;

  // Expansion panel states
  let configExpanded = false;
  let instructionsExpanded = false;
  let uploadExpanded = false;
  let libraryExpanded = true;
  let historyExpanded = true;

  // Query history storage
  let queryHistory = [];

  // Deletion dialog states
  let fileToDelete = null;
  let showDeleteConfirm = false;

  // Drag & drop state
  let isDragOver = false;

  // Theme state
  let isLightTheme = false;
  let isDbConnected = false;

  function toggleTheme() {
    isLightTheme = !isLightTheme;
    if (isLightTheme) {
      document.body.classList.add("light-theme");
    } else {
      document.body.classList.remove("light-theme");
    }
  }

  function appendLog(message) {
    const timestamp = new Date().toLocaleTimeString();
    logs = [...logs, `[${timestamp}] ${message}`];
  }

  async function fetchDocuments() {
    try {
      const res = await fetch(`${API_BASE}/documents`);
      if (res.ok) {
        const data = await res.json();
        documents = data.documents || [];
        isDbConnected = true;
      } else {
        appendLog("[Error] Failed to fetch document catalog.");
        isDbConnected = false;
      }
    } catch (err) {
      appendLog(`[Error] Network error fetching documents: ${err.message}`);
      isDbConnected = false;
    }
  }

  async function handleQuery() {
    if (!queryText.trim() || isQuerying) return;
    
    const currentQuery = queryText;
    queryText = "";
    isQuerying = true;
    
    appendLog(`[Query] Dispatching request: "${currentQuery}" (Mode: ${queryMode.toUpperCase()})`);
    
    // Add to query history list
    queryHistory = [...queryHistory, { query: currentQuery, mode: queryMode }];
    
    // Add user message to chat
    chatHistory = [...chatHistory, { role: "user", content: currentQuery }];

    try {
      const res = await fetch(`${API_BASE}/query`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ 
          query: currentQuery, 
          mode: queryMode, 
          history: chatHistory,
          service: selectedService,
          apiKey: serviceApiKey,
          llamaKey: llamaParseApiKey,
          customInstructions: customInstructions
        })
      });

      if (res.ok) {
        const data = await res.json();
        
        metrics = {
          latency_ms: data.latency_ms || 0,
          tokens_used: data.tokens_used || 0
        };

        // Synthesize response markdown
        let reply = "";
        if (queryMode === "general") {
          reply = data.summary || "";
        } else {
          reply = `### Clinical Summary\n${data.summary || ""}\n\n`;
          if (data.methodology_cohort_size) {
            reply += `**Cohort Details:** ${data.methodology_cohort_size}\n\n`;
          }
          if (data.key_findings) {
            reply += `**Key Results:** ${data.key_findings}\n\n`;
          }
          if (data.clinical_implications) {
            reply += `**Implications:** ${data.clinical_implications}`;
          }
        }

        chatHistory = [...chatHistory, { role: "assistant", content: reply }];
        citedSources = data.citations || [];
        
        // Parse cited sources to extract document names and page numbers dynamically
        const parsedMatches = [];
        citedSources.forEach(cit => {
          // Parse citation label e.g., "[ENT_Care_Manual, p. 12]"
          const regex = /\[([^,]+),\s*p\.\s*([^\]]+)\]/;
          const match = cit.match(regex);
          if (match) {
            const shortName = match[1].trim();
            const pageNum = match[2].trim();
            
            // Find corresponding document filename in our catalog
            const fullDoc = documents.find(doc => {
              const stem = doc.replace(/\.[^/.]+$/, "");
              return stem.toLowerCase().startsWith(shortName.replace(/\.\.\.$/, "").toLowerCase()) ||
                     shortName.replace(/\.\.\.$/, "").toLowerCase().startsWith(stem.toLowerCase());
            }) || shortName;
            
            const existing = parsedMatches.find(item => item.doc === fullDoc);
            if (existing) {
              if (!existing.pages.includes(pageNum)) {
                existing.pages.push(pageNum);
              }
            } else {
              parsedMatches.push({ doc: fullDoc, pages: [pageNum] });
            }
          }
        });
        activeMatches = parsedMatches;

        appendLog(`[Success] LLM synthesized response (Latency: ${data.latency_ms}ms, Tokens: ${data.tokens_used})`);
      } else {
        const errData = await res.json();
        const errMsg = errData.detail || "Unknown error";
        chatHistory = [...chatHistory, { role: "assistant", content: `Query execution failed: ${errMsg}` }];
        appendLog(`[Error] Synthesis failed: ${errMsg}`);
      }
    } catch (err) {
      chatHistory = [...chatHistory, { role: "assistant", content: `Network error: ${err.message}` }];
      appendLog(`[Error] Network error during query: ${err.message}`);
    } finally {
      isQuerying = false;
    }
  }

  async function uploadFile(file) {
    if (!file || isUploading) return;
    
    isUploading = true;
    uploadStatus = "Uploading...";
    appendLog(`[Ingest] Transferring file: ${file.name}`);

    const formData = new FormData();
    formData.append("file", file);
    if (llamaParseApiKey) {
      formData.append("llamaKey", llamaParseApiKey);
    }

    try {
      const res = await fetch(`${API_BASE}/upload`, {
        method: "POST",
        body: formData
      });

      if (res.ok) {
        const data = await res.json();
        uploadStatus = "Success";
        appendLog(`[Ingest] Parsing PDF sequential columns and tables...`);
        appendLog(`[Success] Document registered: ${file.name}`);
        await fetchDocuments();
      } else {
        const errData = await res.json();
        uploadStatus = "Failed";
        appendLog(`[Error] Ingestion failed: ${errData.detail || "Unknown error"}`);
      }
    } catch (err) {
      uploadStatus = "Error";
      appendLog(`[Error] Network failure during upload: ${err.message}`);
    } finally {
      isUploading = false;
      setTimeout(() => { uploadStatus = ""; }, 3000);
    }
  }

  async function deleteFile(filename) {
    appendLog(`[Ingest] Initiating document deletion: ${filename}`);
    try {
      const res = await fetch(`${API_BASE}/documents/${encodeURIComponent(filename)}`, {
        method: "DELETE"
      });
      if (res.ok) {
        appendLog(`[Success] Document deleted: ${filename}`);
        await fetchDocuments();
      } else {
        const errData = await res.json();
        appendLog(`[Error] Deletion failed: ${errData.detail || "Unknown error"}`);
      }
    } catch (err) {
      appendLog(`[Error] Network error during deletion: ${err.message}`);
    }
  }

  function handleFileChange(e) {
    if (e.target.files && e.target.files[0]) {
      uploadFile(e.target.files[0]);
    }
  }

  function handleDrop(e) {
    e.preventDefault();
    isDragOver = false;
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      uploadFile(e.dataTransfer.files[0]);
    }
  }

  onMount(() => {
    fetchDocuments();
    // Poll the backend database/server status every 5 seconds
    const interval = setInterval(fetchDocuments, 5000);
    return () => clearInterval(interval);
  });
</script>

<svelte:body class:light-theme={isLightTheme} />

<main class="console-app">
  <!-- Header -->
  <header class="app-header">
    <div class="header-logo">
      <svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
        <path d="M12 2L2 7l10 5 10-5-10-5zM2 17l10 5 10-5M2 12l10 5 10-5"/>
      </svg>
      <h1>MedBoard Knowledge Query System</h1>
    </div>
    <div class="header-actions">
      <button class="theme-toggle-btn" on:click={toggleTheme} aria-label="Toggle theme">
        {#if isLightTheme}
          <!-- Moon Icon -->
          <svg class="icon-sm" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/>
          </svg>
        {:else}
          <!-- Sun Icon -->
          <svg class="icon-sm" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <circle cx="12" cy="12" r="5"/>
            <line x1="12" y1="1" x2="12" y2="3"/>
            <line x1="12" y1="21" x2="12" y2="23"/>
            <line x1="4.22" y1="4.22" x2="5.64" y2="5.64"/>
            <line x1="18.36" y1="18.36" x2="19.78" y2="19.78"/>
            <line x1="1" y1="12" x2="3" y2="12"/>
            <line x1="21" y1="12" x2="23" y2="12"/>
            <line x1="4.22" y1="19.78" x2="5.64" y2="18.36"/>
            <line x1="18.36" y1="5.64" x2="19.78" y2="4.22"/>
          </svg>
        {/if}
      </button>
      <div class="header-status">
        <span class="status-light" class:active={isDbConnected} class:disconnected={!isDbConnected}></span>
        <span class="status-text">{isDbConnected ? 'DATABASE CONNECTED' : 'DATABASE DISCONNECTED'}</span>
      </div>
    </div>
  </header>

  <!-- Dashboard Container -->
  <div class="dashboard-grid">
    
    <!-- LEFT SIDEBAR: Ingestion & Inventory -->
    <aside class="panel left-sidebar">
      <!-- CONFIGURATIONS PANEL -->
      <section class="section config-section">
        <button class="collapsible-header" on:click={() => configExpanded = !configExpanded}>
          <h2>Configurations</h2>
          <svg class="icon-sm toggle-arrow" class:rotated={configExpanded} viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <polyline points="6 9 12 15 18 9"/>
          </svg>
        </button>
        {#if configExpanded}
          <div class="collapsible-content">
            <div class="config-field">
              <label for="service-select">LLM Provider</label>
              <select id="service-select" bind:value={selectedService}>
                <option value="google">Google Gemini</option>
                <option value="openai">OpenAI GPT</option>
                <option value="anthropic">Anthropic Claude</option>
              </select>
            </div>
            
            <div class="config-field">
              <label for="api-key">LLM API Key</label>
              <div class="password-wrapper">
                <input 
                  type={showServiceKey ? "text" : "password"} 
                  id="api-key" 
                  placeholder="API Key (Local fallback if blank)" 
                  bind:value={serviceApiKey} 
                />
                <button 
                  type="button" 
                  class="eye-btn" 
                  on:mousedown={() => showServiceKey = true}
                  on:mouseup={() => showServiceKey = false}
                  on:mouseleave={() => showServiceKey = false}
                  on:touchstart={(e) => { e.preventDefault(); showServiceKey = true; }}
                  on:touchend={(e) => { e.preventDefault(); showServiceKey = false; }}
                  tabindex="-1"
                  aria-label="Hold to view key"
                >
                  <svg class="icon-sm" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/>
                    <circle cx="12" cy="12" r="3"/>
                  </svg>
                </button>
              </div>
            </div>

            <div class="config-field">
              <label for="llama-key">LlamaParse Key</label>
              <div class="password-wrapper">
                <input 
                  type={showLlamaKey ? "text" : "password"} 
                  id="llama-key" 
                  placeholder="LlamaParse Key (Local fallback)" 
                  bind:value={llamaParseApiKey} 
                />
                <button 
                  type="button" 
                  class="eye-btn" 
                  on:mousedown={() => showLlamaKey = true}
                  on:mouseup={() => showLlamaKey = false}
                  on:mouseleave={() => showLlamaKey = false}
                  on:touchstart={(e) => { e.preventDefault(); showLlamaKey = true; }}
                  on:touchend={(e) => { e.preventDefault(); showLlamaKey = false; }}
                  tabindex="-1"
                  aria-label="Hold to view LlamaParse key"
                >
                  <svg class="icon-sm" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/>
                    <circle cx="12" cy="12" r="3"/>
                  </svg>
                </button>
              </div>
            </div>
          </div>
        {/if}
      </section>

      <!-- USER INSTRUCTIONS PANEL -->
      <section class="section instructions-section">
        <button class="collapsible-header tooltip-container" on:click={() => instructionsExpanded = !instructionsExpanded}>
          <h2>User Instructions</h2>
          <span class="tooltip-trigger">
            <svg class="icon-sm" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <circle cx="12" cy="12" r="10"/>
              <path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"/>
              <line x1="12" y1="17" x2="12.01" y2="17"/>
            </svg>
          </span>
          <span class="tooltip-bubble">add your own instructions. The model may or may not listen to you tho. Vibes man!!!</span>
          <svg class="icon-sm toggle-arrow" class:rotated={instructionsExpanded} viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <polyline points="6 9 12 15 18 9"/>
          </svg>
        </button>
        {#if instructionsExpanded}
          <div class="collapsible-content">
            <div class="config-field">
              <textarea 
                placeholder="Add custom system instructions or search constraints..." 
                bind:value={customInstructions}
                rows="2"
              ></textarea>
            </div>
          </div>
        {/if}
      </section>

      <!-- UPLOAD DOCUMENTS PANEL -->
      <section class="section">
        <button class="collapsible-header tooltip-container" on:click={() => uploadExpanded = !uploadExpanded}>
          <h2>Upload Documents</h2>
          <span class="tooltip-trigger">
            <svg class="icon-sm" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <circle cx="12" cy="12" r="10"/>
              <path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"/>
              <line x1="12" y1="17" x2="12.01" y2="17"/>
            </svg>
          </span>
          <span class="tooltip-bubble">PDF Only</span>
          <svg class="icon-sm toggle-arrow" class:rotated={uploadExpanded} viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <polyline points="6 9 12 15 18 9"/>
          </svg>
        </button>
        {#if uploadExpanded}
          <div class="collapsible-content">
            <div 
              class="drop-zone" 
              class:dragover={isDragOver}
              on:dragover={(e) => { e.preventDefault(); isDragOver = true; }}
              on:dragleave={(e) => { e.preventDefault(); isDragOver = false; }}
              on:drop={handleDrop}
              role="region"
              aria-label="PDF drop zone"
            >
              <input type="file" id="pdf-file" accept=".pdf" on:change={handleFileChange} />
              <label for="pdf-file" class="drop-label">
                <svg class="icon-lg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
                  <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4M17 8l-5-5-5 5M12 3v12"/>
                </svg>
                <span>Drag & drop PDF here</span>
                <span class="sub-label">or click to browse filesystem</span>
              </label>
            </div>
            {#if uploadStatus}
              <div class="status-indicator" class:error={uploadStatus === "Failed" || uploadStatus === "Error"}>
                {uploadStatus.toUpperCase()}
              </div>
            {/if}
          </div>
        {/if}
      </section>

      <!-- YOUR LIBRARY PANEL -->
      <section class="section docs-section">
        <button class="collapsible-header" on:click={() => libraryExpanded = !libraryExpanded}>
          <h2>Your Library</h2>
          <svg class="icon-sm toggle-arrow" class:rotated={libraryExpanded} viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <polyline points="6 9 12 15 18 9"/>
          </svg>
        </button>
        {#if libraryExpanded}
          <div class="collapsible-content doc-list">
            {#if documents.length === 0}
              <div class="empty-state">No documents in index.</div>
            {:else}
              {#each documents as doc}
                <div class="doc-item library-item">
                  <svg class="icon-sm" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
                    <polyline points="14 2 14 8 20 8"/>
                  </svg>
                  <span class="doc-name">{doc}</span>
                  <button 
                    type="button" 
                    class="delete-doc-btn" 
                    on:click={() => { fileToDelete = doc; showDeleteConfirm = true; }}
                    aria-label="Delete document"
                  >
                    <svg class="icon-sm" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                      <polyline points="3 6 5 6 21 6"/>
                      <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/>
                      <line x1="10" y1="11" x2="10" y2="17"/>
                      <line x1="14" y1="11" x2="14" y2="17"/>
                    </svg>
                  </button>
                </div>
              {/each}
            {/if}
          </div>
        {/if}
      </section>

      <!-- MAGNIFYING GLASS 8-BIT ANIMATION PANEL -->
      <section class="section animation-section">
        <h2>System Status</h2>
        <div class="animation-container">
          <svg class="pixel-doc" viewBox="0 0 16 16" width="64" height="64" style="image-rendering: pixelated;">
            <rect x="2" y="1" width="12" height="14" fill="#1b1b22" stroke="#ff7d3b" stroke-width="1"/>
            <line x1="4" y1="4" x2="12" y2="4" stroke="#ff7d3b" stroke-width="1" stroke-dasharray="1 1"/>
            <line x1="4" y1="7" x2="12" y2="7" stroke="#ff7d3b" stroke-width="1" stroke-dasharray="1 1"/>
            <line x1="4" y1="10" x2="10" y2="10" stroke="#ff7d3b" stroke-width="1" stroke-dasharray="1 1"/>
          </svg>
          <svg class="pixel-glass" viewBox="0 0 16 16" width="32" height="32" style="image-rendering: pixelated;">
            <rect x="3" y="3" width="6" height="6" fill="none" stroke="#ffffff" stroke-width="1"/>
            <line x1="8" y1="8" x2="13" y2="13" stroke="#ff7d3b" stroke-width="2"/>
          </svg>
        </div>
      </section>
    </aside>

    <!-- MIDDLE COLUMN: Conversation & Input -->
    <section class="panel main-chatbot">
      <div class="chat-viewport">
        {#if chatHistory.length === 0}
          <div class="chat-intro">
            <svg class="icon-xl" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1">
              <rect x="3" y="3" width="18" height="18" rx="2" ry="2"/>
              <line x1="9" y1="9" x2="15" y2="9"/>
              <line x1="9" y1="13" x2="15" y2="13"/>
              <line x1="9" y1="17" x2="11" y2="17"/>
            </svg>
            <p>Ready to query active medical documents.</p>
            <p class="sub-label">Select query mode below and submit your query.</p>
          </div>
        {:else}
          <div class="chat-messages">
            {#each chatHistory as msg}
              <div class="message-wrapper {msg.role}">
                <div class="message-meta">
                  {msg.role === "user" ? "[SURGEON]" : "[CLINICAL AI]"}
                </div>
                <div class="message-body">
                  {#if msg.role === "user"}
                    {msg.content}
                  {:else}
                    {@html marked(msg.content)}
                  {/if}
                </div>
              </div>
            {/each}
            {#if isQuerying}
              <div class="message-wrapper assistant loading">
                <div class="message-meta">[CLINICAL AI]</div>
                <div class="message-body pulse">Synthesizing clinical report...</div>
              </div>
            {/if}
          </div>
        {/if}
      </div>

      <div class="chat-controls">
        <div class="mode-toggle">
          <label class="toggle-btn" class:selected={queryMode === "general"}>
            <input type="radio" name="mode" value="general" bind:group={queryMode} />
            <span>General Query</span>
          </label>
          <label class="toggle-btn" class:selected={queryMode === "report"}>
            <input type="radio" name="mode" value="report" bind:group={queryMode} />
            <span>Structured Report</span>
          </label>
        </div>

        <form class="input-form" on:submit={(e) => { e.preventDefault(); handleQuery(); }}>
          <input 
            type="text" 
            placeholder="Search medical guidelines or studies..." 
            bind:value={queryText}
            disabled={isQuerying}
          />
          <button type="submit" disabled={isQuerying || !queryText.trim()} aria-label="Send clinical query">
            <svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <line x1="22" y1="2" x2="11" y2="13"/>
              <polygon points="22 2 15 22 11 13 2 9 22 2"/>
            </svg>
          </button>
        </form>
      </div>
    </section>

    <!-- RIGHT SIDEBAR: Citation Verification & Highlights -->
    <aside class="panel right-sidebar">
      <section class="section">
        <h2>Citations</h2>
        <div class="citations-container">
          {#if citedSources.length === 0}
            <div class="empty-state">No sources referenced in current view.</div>
          {:else}
            {#each citedSources as cit}
              <div class="citation-card">
                <div class="cit-header">
                  <svg class="icon-sm" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
                  </svg>
                  <span>{cit}</span>
                </div>
                <p class="cit-body">Document verified in secure Qdrant index.</p>
              </div>
            {/each}
          {/if}
        </div>
      </section>

      <section class="section">
        <h2>Documents in Query</h2>
        <div class="active-matches-container">
          {#if activeMatches.length === 0}
            <div class="empty-state">No active document database matches.</div>
          {:else}
            {#each activeMatches as match}
              <div class="active-match-card">
                <div class="match-indicator"></div>
                <div class="match-info">
                  <span class="match-name">{match.doc}</span>
                  <span class="match-status">Pages: {match.pages.join(', ')}</span>
                </div>
              </div>
            {/each}
          {/if}
        </div>
      </section>
      <!-- QUERY HISTORY PANEL -->
      <section class="section">
        <button class="collapsible-header" on:click={() => historyExpanded = !historyExpanded}>
          <h2>Query History</h2>
          <svg class="icon-sm toggle-arrow" class:rotated={historyExpanded} viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <polyline points="6 9 12 15 18 9"/>
          </svg>
        </button>
        {#if historyExpanded}
          <div class="collapsible-content history-container">
            <div class="history-group">
              <h3>General Queries</h3>
              {#if queryHistory.filter(q => q.mode === 'general').length === 0}
                <div class="empty-state">No general queries recorded.</div>
              {:else}
                <ul class="history-list">
                  {#each queryHistory.filter(q => q.mode === 'general') as item}
                    <li class="history-item">{item.query}</li>
                  {/each}
                </ul>
              {/if}
            </div>
            
            <div class="history-group">
              <h3>Reports</h3>
              {#if queryHistory.filter(q => q.mode === 'report').length === 0}
                <div class="empty-state">No report queries recorded.</div>
              {:else}
                <ul class="history-list">
                  {#each queryHistory.filter(q => q.mode === 'report') as item}
                    <li class="history-item">{item.query}</li>
                  {/each}
                </ul>
              {/if}
            </div>
          </div>
        {/if}
      </section>

      {#if metrics}
        <section class="section metrics-section">
          <h2>Metrics</h2>
          <div class="metrics-grid">
            <div class="metric-box">
              <span class="metric-val">{metrics.latency_ms}ms</span>
              <span class="metric-label">Latency</span>
            </div>
            <div class="metric-box">
              <span class="metric-val">{metrics.tokens_used}</span>
              <span class="metric-label">Tokens</span>
            </div>
          </div>
        </section>
      {/if}
    </aside>

  </div>
</main>

{#if showDeleteConfirm}
  <div class="modal-backdrop">
    <div class="modal-card">
      <h3>Delete Document</h3>
      <p>If you want to query this doc again reliably, you should upload it again. Are you sure you want to delete <strong>{fileToDelete}</strong>?</p>
      <div class="modal-actions">
        <button class="modal-btn cancel" on:click={() => { showDeleteConfirm = false; fileToDelete = null; }}>Cancel</button>
        <button class="modal-btn confirm" on:click={() => { deleteFile(fileToDelete); showDeleteConfirm = false; fileToDelete = null; }}>Confirm</button>
      </div>
    </div>
  </div>
{/if}
