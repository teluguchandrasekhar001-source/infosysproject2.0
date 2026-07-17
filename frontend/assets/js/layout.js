/* ============================================================
   SalesGenieAI - Shared Layout (Sidebar + Topbar)
   Inject: Layout.render(pageTitle, pageSubtitle)
   ============================================================ */

const Layout = {
  sidebar: `
    <aside class="sidebar" id="sidebar">
      <div class="sidebar-logo">
        <div class="logo-icon">🧞</div>
        <div>
          <div class="logo-text">SalesGenieAI</div>
          <div class="logo-sub">AI Sales Intelligence</div>
        </div>
      </div>
      <nav class="sidebar-nav">
        <div class="nav-section">Main</div>
        <a class="nav-item" href="dashboard.html">
          <span class="nav-icon">📊</span> Dashboard
        </a>
        <a class="nav-item" href="analytics.html">
          <span class="nav-icon">📈</span> Analytics
        </a>
        <div class="nav-section">CRM</div>
        <a class="nav-item" href="customers.html">
          <span class="nav-icon">👥</span> Customers
        </a>
        <a class="nav-item" href="leads.html">
          <span class="nav-icon">🎯</span> Leads
        </a>
        <div class="nav-section">Communication</div>
        <a class="nav-item" href="communication.html">
          <span class="nav-icon">📧</span> Email & WhatsApp
        </a>
        <div class="nav-section">Intelligence</div>
        <a class="nav-item" href="chatbot.html">
          <span class="nav-icon">🤖</span> AI Assistant
        </a>
        <a class="nav-item" href="reports.html">
          <span class="nav-icon">📋</span> Reports
        </a>
      </nav>
      <div class="sidebar-bottom">
        <div class="user-info">
          <div class="user-avatar">U</div>
          <div>
            <div class="user-name">Loading...</div>
            <div class="user-role">User</div>
          </div>
          <button id="logout-btn" style="margin-left:auto;color:#ef4444;font-size:1.1rem;background:none;border:none;cursor:pointer;" title="Logout">⏻</button>
        </div>
      </div>
    </aside>`,

  topbar: (title, subtitle) => `
    <header class="topbar">
      <button class="sidebar-toggle" id="sidebar-toggle">☰</button>
      <div>
        <div class="topbar-title">${title}</div>
        ${subtitle ? `<div class="topbar-sub">${subtitle}</div>` : ''}
      </div>
      <div class="topbar-spacer"></div>
      <div class="topbar-search">
        <span>🔍</span>
        <input type="text" placeholder="Search anything...">
      </div>
      <button class="topbar-btn" title="Notifications">
        🔔 <span class="badge">3</span>
      </button>
      <button class="topbar-btn" title="Settings" onclick="window.location.href='reports.html'">⚙️</button>
    </header>`,

  render(containerId, title, subtitle) {
    const el = document.getElementById(containerId);
    if (!el) return;
    const layout = document.createElement('div');
    layout.className = 'app-layout';
    layout.innerHTML = this.sidebar + `
      <div class="main-content" id="main-content">
        ${this.topbar(title, subtitle)}
        <div class="page-content" id="page-content"></div>
      </div>`;
    el.replaceWith(layout);
  }
};
