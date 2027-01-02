(() => {
  const name = document.getElementById("account-name");
  const note = document.getElementById("account-note");
  const login = document.getElementById("google-login");
  const guest = document.getElementById("guest-mode");
  const clear = document.getElementById("clear-memory");
  let csrf = "";
  async function load() {
    const response = await fetch("/auth/session", {cache:"no-store"});
    if (!response.ok) throw new Error("Account unavailable");
    const session = await response.json();
    csrf = session.csrf;
    name.textContent = session.signed_in ? session.name : "Guest mode";
    note.textContent = session.signed_in
      ? "Your conversation memory is linked to your Google account."
      : session.google_enabled ? "Guest memory is reserved for this browser."
      : "Guest memory is reserved for this browser. Google sign-in is not configured yet.";
    if (new URLSearchParams(location.search).get("auth") === "failed") {
      note.textContent = "Google sign-in failed. Please try again.";
    }
    login.hidden = session.signed_in || !session.google_enabled;
    guest.hidden = !session.signed_in;
  }
  async function post(path) {
    const response = await fetch(path, {method:"POST", headers:{"X-Anjay-CSRF":csrf}});
    if (!response.ok) throw new Error("Request failed");
  }
  guest.onclick = async () => {
    try { await post("/auth/logout"); location.assign("/"); }
    catch (_) { note.textContent = "Could not sign out. Please reload."; }
  };
  clear.onclick = async () => {
    if (!confirm("Permanently clear this account's conversation memory?")) return;
    try { await post("/auth/memory/clear"); location.assign("/"); }
    catch (_) { note.textContent = "Could not clear memory. Please reload."; }
  };
  load().catch(() => { note.textContent = "Account service unavailable."; });
})();
