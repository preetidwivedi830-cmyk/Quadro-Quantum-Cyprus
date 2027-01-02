# Google sign-in and memory

Create a Google Cloud OAuth client of type Web application. Add this authorized redirect URI:

`https://quadro-quantum-cyprus-3.onrender.com/auth/google/callback`

Set these values in the Render service Environment page:

- `GOOGLE_CLIENT_ID` and `GOOGLE_CLIENT_SECRET` from the OAuth client
- `GOOGLE_REDIRECT_URI` to the exact callback URL above
- `ANJAY_SESSION_SECRET` to a unique random secret of at least 32 bytes
- `ANJAY_MEMORY_DB` to a SQLite file on a persistent disk, for example `/var/data/anjay.sqlite3`, if one is mounted

Generate the session secret locally with `python -c "import secrets; print(secrets.token_urlsafe(48))"`. Keep it private and stable across deployments. HTTPS cookies are enabled by default. For local HTTP development only, set `ANJAY_COOKIE_SECURE=false` and use a matching local callback URI.

Without a persistent disk, the default SQLite database is stored on the service's ephemeral filesystem and may disappear on redeploy. Google sign-in requires all four OAuth and session settings. Guests can chat without Google and have separate browser-session memory. Signed-in users can recover their stored messages on another device. Guest history is not automatically transferred to an account. The latest 12 messages are provided to the model, with a maximum of 1,000 stored messages per account and 100 per guest. Users can clear their own memory from the account panel.
