// CLIMA-Sentinel Osun - login gate (Supabase Auth, no extra libraries)
// Uses the shared dqsentinel-pilot Supabase project. Accounts are created by the
// admin in Supabase (Authentication > Users); there is no public sign-up.
(function () {
  const SUPABASE_URL = "https://xzwjhbepttecghwvoogz.supabase.co";
  const SUPABASE_KEY = "sb_publishable_eVkgrZ3ZM5XqWx-uLfR0rg_fluTH8Gi"; // public key
  const STORE = "clima_session";

  // hide the page until we know the user is signed in
  const hide = document.createElement("style");
  hide.id = "clima-hide";
  hide.textContent = "body>*:not(#clima-login){visibility:hidden}";
  document.documentElement.appendChild(hide);

  function load() { try { return JSON.parse(localStorage.getItem(STORE)); } catch { return null; } }
  function save(s) { try { localStorage.setItem(STORE, JSON.stringify(s)); } catch {} }
  function clear() { try { localStorage.removeItem(STORE); } catch {} }

  async function auth(path, body, token) {
    const r = await fetch(SUPABASE_URL + "/auth/v1/" + path, {
      method: "POST",
      headers: Object.assign({ "apikey": SUPABASE_KEY, "content-type": "application/json" },
                             token ? { "authorization": "Bearer " + token } : {}),
      body: JSON.stringify(body || {})
    });
    const data = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(data.error_description || data.msg || data.message || "Sign-in failed");
    return data;
  }
  function keep(d) {
    const s = { access_token: d.access_token, refresh_token: d.refresh_token,
                expires_at: Math.floor(Date.now() / 1000) + (d.expires_in || 3600),
                email: d.user && d.user.email };
    save(s); return s;
  }

  async function session() {
    let s = load();
    if (!s) return null;
    if (s.expires_at - 60 > Date.now() / 1000) return s;
    try { return keep(await auth("token?grant_type=refresh_token", { refresh_token: s.refresh_token })); }
    catch { clear(); return null; }
  }

  function unlock(s) {
    const h = document.getElementById("clima-hide"); if (h) h.remove();
    const box = document.getElementById("clima-login"); if (box) box.remove();
    const nav = document.querySelector("nav");
    if (nav && !document.getElementById("clima-user")) {
      const u = document.createElement("span");
      u.id = "clima-user";
      u.style.cssText = "margin-left:auto;display:flex;align-items:center;gap:10px;font-size:13px;color:#5d6b77";
      u.innerHTML = '<span></span><a href="#" style="padding:10px 0;color:#0b5c8a;text-decoration:none;font-weight:600">Sign out</a>';
      u.firstChild.textContent = s.email || "";
      u.lastChild.onclick = async (e) => {
        e.preventDefault();
        try { await auth("logout", {}, s.access_token); } catch {}
        clear(); location.reload();
      };
      nav.appendChild(u);
    }
    document.dispatchEvent(new Event("clima-ready"));
  }

  function showLogin(msg) {
    if (document.getElementById("clima-login")) return;
    const d = document.createElement("div");
    d.id = "clima-login";
    d.style.cssText = "position:fixed;inset:0;background:#f6f8fa;display:flex;align-items:center;justify-content:center;z-index:9999;font-family:system-ui,-apple-system,'Segoe UI',Roboto,sans-serif;padding:16px";
    d.innerHTML = `
      <form style="background:#fff;border:1px solid #dde3e8;border-radius:10px;padding:24px;width:100%;max-width:360px">
        <div style="background:#0b5c8a;color:#fff;margin:-24px -24px 18px;padding:16px 24px;border-radius:10px 10px 0 0">
          <div style="font-size:19px;font-weight:700">CLIMA-Sentinel Osun</div>
          <div style="font-size:12px;opacity:.9;margin-top:3px">Data-quality-aware climate early warning</div>
        </div>
        <label style="font-size:12px;color:#5d6b77">Email</label>
        <input name="email" type="email" required autocomplete="username" style="width:100%;font-size:15px;padding:8px;margin:4px 0 12px;border:1px solid #dde3e8;border-radius:6px;box-sizing:border-box">
        <label style="font-size:12px;color:#5d6b77">Password</label>
        <input name="password" type="password" required autocomplete="current-password" style="width:100%;font-size:15px;padding:8px;margin:4px 0 16px;border:1px solid #dde3e8;border-radius:6px;box-sizing:border-box">
        <button type="submit" style="width:100%;font-size:15px;padding:10px;border:0;border-radius:6px;background:#0b5c8a;color:#fff;cursor:pointer">Sign in</button>
        <div class="m" style="color:#c0392b;font-size:13px;margin-top:10px;min-height:18px"></div>
        <div style="font-size:11px;color:#5d6b77;margin-top:6px;line-height:1.4">Access is by invitation. Contact the project team at the Institute of Public Health, OAU, Ile-Ife.</div>
      </form>`;
    document.body.appendChild(d);
    const f = d.querySelector("form"), m = d.querySelector(".m");
    if (msg) m.textContent = msg;
    f.onsubmit = async (e) => {
      e.preventDefault(); m.textContent = "Signing in…";
      try {
        const s = keep(await auth("token?grant_type=password",
                       { email: f.email.value.trim(), password: f.password.value }));
        unlock(s);
      } catch (err) { m.textContent = err.message === "Invalid login credentials" ? "Wrong email or password." : err.message; }
    };
  }

  // used by the bulletin page to prove the user is signed in
  window.climaAuth = { token: async () => { const s = await session(); return s && s.access_token; },
                       signOut: () => { clear(); location.reload(); } };

  async function start() {
    const s = await session();
    if (s) unlock(s); else showLogin();
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();
