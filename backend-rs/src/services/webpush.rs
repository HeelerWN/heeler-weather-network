use aes_gcm::{
    aead::{Aead, KeyInit},
    Aes128Gcm, Nonce,
};
use anyhow::{anyhow, Result};
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine as _};
use chrono::Utc;
use hkdf::Hkdf;
use p256::{
    ecdh::diffie_hellman,
    ecdsa::{signature::Signer, Signature, SigningKey},
    elliptic_curve::sec1::ToSec1Point,
    PublicKey, SecretKey,
};

fn generate_p256_secret() -> SecretKey {
    loop {
        let mut bytes = [0u8; 32];
        OsRng.fill_bytes(&mut bytes);
        if let Ok(sk) = SecretKey::from_slice(&bytes) {
            return sk;
        }
    }
}
use rand_core::{OsRng, RngCore};
use reqwest::{Client, StatusCode};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::Sha256;
use std::fs;
use std::path::Path;

const VAPID_SUBJECT: &str = "mailto:admin@heelerwn.com";

#[derive(Debug, Clone, Serialize, Deserialize)]
struct VapidDiskFile {
    private_key_b64: String,
    public_key_b64: String,
}

#[derive(Clone)]
pub struct VapidKeys {
    secret: SecretKey,
    pub public_key_b64: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PushSubscriptionRecord {
    pub endpoint: String,
    pub p256dh: String,
    pub auth: String,
    pub county: String,
    pub location_name: String,
    pub alert_scope: String, // "county_only" | "statewide_severe"
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PushSendOutcome {
    Delivered,
    Gone,
    Failed,
}

impl VapidKeys {
    /// Loads persistent P-256 VAPID keys from `{data_dir}/vapid_keys.json` or generates new ones.
    pub fn load_or_create(data_dir: &str) -> Result<Self> {
        let dir = Path::new(data_dir);
        fs::create_dir_all(dir)?;
        let path = dir.join("vapid_keys.json");

        if path.exists() {
            // Ensure existing VAPID private key file stays strictly owner-only (0600)
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = fs::set_permissions(&path, fs::Permissions::from_mode(0o600));
            }
            let raw = fs::read_to_string(&path)
                .map_err(|e| anyhow!("Refusing to overwrite existing {:?}: {}", path, e))?;
            let disk: VapidDiskFile = serde_json::from_str(&raw)
                .map_err(|e| anyhow!("Invalid existing {:?}: {}", path, e))?;
            let priv_bytes = URL_SAFE_NO_PAD
                .decode(disk.private_key_b64.trim())
                .map_err(|e| anyhow!("Corrupt private key in {:?}: {}", path, e))?;
            let secret = SecretKey::from_slice(&priv_bytes)
                .map_err(|e| anyhow!("Invalid P-256 key in {:?}: {}", path, e))?;
            let pub_b64 = encode_uncompressed_pubkey(&secret.public_key());
            return Ok(Self {
                secret,
                public_key_b64: pub_b64,
            });
        }

        let secret = generate_p256_secret();
        let private_key_b64 = URL_SAFE_NO_PAD.encode(secret.to_bytes());
        let public_key_b64 = encode_uncompressed_pubkey(&secret.public_key());
        let disk = VapidDiskFile {
            private_key_b64,
            public_key_b64: public_key_b64.clone(),
        };
        let content = serde_json::to_string_pretty(&disk)?;
        #[cfg(unix)]
        {
            use std::io::Write;
            use std::os::unix::fs::OpenOptionsExt;
            let mut f = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&path)?;
            f.write_all(content.as_bytes())?;
        }
        #[cfg(not(unix))]
        {
            fs::write(&path, content)?;
        }

        Ok(Self {
            secret,
            public_key_b64,
        })
    }

    /// Builds an RFC 8292 `Authorization: vapid t=<jwt>, k=<pub>` header for the push endpoint origin.
    pub fn build_authorization_header(&self, endpoint: &str) -> Result<String> {
        let parsed = reqwest::Url::parse(endpoint)?;
        let origin = parsed.origin().ascii_serialization();
        if origin == "null" {
            return Err(anyhow!("Invalid push endpoint origin"));
        }

        let header_b64 = URL_SAFE_NO_PAD.encode(r#"{"typ":"JWT","alg":"ES256"}"#);
        let exp = Utc::now().timestamp() + 3600;
        let claims = json!({
            "aud": origin,
            "exp": exp,
            "sub": VAPID_SUBJECT,
        });
        let claims_b64 = URL_SAFE_NO_PAD.encode(serde_json::to_vec(&claims)?);
        let signing_input = format!("{}.{}", header_b64, claims_b64);

        let signing_key = SigningKey::from(&self.secret);
        let sig: Signature = signing_key.sign(signing_input.as_bytes());
        let sig_b64 = URL_SAFE_NO_PAD.encode(sig.to_bytes());

        Ok(format!(
            "vapid t={}.{}, k={}",
            signing_input, sig_b64, self.public_key_b64
        ))
    }
}

fn encode_uncompressed_pubkey(pk: &PublicKey) -> String {
    let pt = pk.to_sec1_point(false);
    URL_SAFE_NO_PAD.encode(pt.as_bytes())
}

/// Encrypts a Web Push payload using RFC 8291 (`aes128gcm`) with random salt and ephemeral P-256 key.
pub fn encrypt_webpush_payload(
    ua_public_b64: &str,
    auth_secret_b64: &str,
    plaintext: &[u8],
) -> Result<Vec<u8>> {
    let ua_pub_bytes = decode_b64_flexible(ua_public_b64)?;
    let auth_bytes = decode_b64_flexible(auth_secret_b64)?;

    let mut salt = [0u8; 16];
    OsRng.fill_bytes(&mut salt);
    let as_secret = generate_p256_secret();

    encrypt_webpush_deterministic(&ua_pub_bytes, &auth_bytes, plaintext, &salt, &as_secret)
}

fn decode_b64_flexible(input: &str) -> Result<Vec<u8>> {
    let trimmed = input.trim().trim_end_matches('=');
    URL_SAFE_NO_PAD
        .decode(trimmed)
        .or_else(|_| base64::engine::general_purpose::STANDARD_NO_PAD.decode(trimmed))
        .map_err(|e| anyhow!("Invalid base64 key: {}", e))
}

/// Deterministic RFC 8291 `aes128gcm` encryption core (testable against official RFC 8291 Section 5 vector).
fn encrypt_webpush_deterministic(
    ua_pub_bytes: &[u8],
    auth_secret: &[u8],
    plaintext: &[u8],
    salt: &[u8; 16],
    as_secret: &SecretKey,
) -> Result<Vec<u8>> {
    if ua_pub_bytes.len() != 65 || ua_pub_bytes[0] != 0x04 {
        return Err(anyhow!("Subscriber p256dh must be a 65-byte uncompressed P-256 public key"));
    }
    if auth_secret.len() != 16 {
        return Err(anyhow!("Subscriber auth secret must be 16 bytes"));
    }

    let ua_public = PublicKey::from_sec1_bytes(ua_pub_bytes)
        .map_err(|e| anyhow!("Invalid subscriber P-256 public key: {}", e))?;
    let as_pub_point = as_secret.public_key().to_sec1_point(false);
    let as_pub_bytes = as_pub_point.as_bytes();

    // 1. ECDH shared secret
    let shared = diffie_hellman(as_secret.to_nonzero_scalar(), ua_public.as_affine());

    // 2. HKDF-SHA-256 combining auth_secret + ECDH secret (RFC 8291 §3.3)
    let hk_auth = Hkdf::<Sha256>::new(Some(auth_secret), shared.raw_secret_bytes().as_slice());
    let mut key_info = Vec::with_capacity(14 + 65 + 65);
    key_info.extend_from_slice(b"WebPush: info\x00");
    key_info.extend_from_slice(ua_pub_bytes);
    key_info.extend_from_slice(as_pub_bytes);
    let mut ikm = [0u8; 32];
    hk_auth
        .expand(&key_info, &mut ikm)
        .map_err(|_| anyhow!("HKDF IKM expansion failed"))?;

    // 3. Derive CEK (16 bytes) and Nonce (12 bytes) from salt + IKM (RFC 8291 §3.4)
    let hk_content = Hkdf::<Sha256>::new(Some(salt), &ikm);
    let mut cek = [0u8; 16];
    hk_content
        .expand(b"Content-Encoding: aes128gcm\x00", &mut cek)
        .map_err(|_| anyhow!("HKDF CEK expansion failed"))?;
    let mut nonce_bytes = [0u8; 12];
    hk_content
        .expand(b"Content-Encoding: nonce\x00", &mut nonce_bytes)
        .map_err(|_| anyhow!("HKDF Nonce expansion failed"))?;

    // RFC 8188 single-record limit (rs = 4096 minus 1-byte delimiter, 16-byte GCM tag, and 86-byte header)
    if plaintext.len() > 3993 {
        return Err(anyhow!("Web Push payload exceeds 3993-byte single-record limit"));
    }

    // 4. Pad plaintext with final-record delimiter 0x02 (RFC 8188 §2) and encrypt with AES-128-GCM
    let mut padded = Vec::with_capacity(plaintext.len() + 1);
    padded.extend_from_slice(plaintext);
    padded.push(0x02);

    let cipher = Aes128Gcm::new_from_slice(&cek).map_err(|_| anyhow!("Invalid AES-128 key"))?;
    let ciphertext = cipher
        .encrypt(Nonce::from_slice(&nonce_bytes), padded.as_ref())
        .map_err(|_| anyhow!("AES-128-GCM encryption failed"))?;

    // 5. Construct RFC 8188 header + ciphertext body:
    //    salt (16) || rs=4096 (4, BE) || idlen=65 (1) || as_pub (65) || ciphertext
    let mut body = Vec::with_capacity(16 + 4 + 1 + 65 + ciphertext.len());
    body.extend_from_slice(salt);
    body.extend_from_slice(&4096u32.to_be_bytes());
    body.push(as_pub_bytes.len() as u8);
    body.extend_from_slice(as_pub_bytes);
    body.extend_from_slice(&ciphertext);

    Ok(body)
}

/// Strict allowlist for official browser/OS Web Push endpoints to prevent SSRF/proxy abuse.
pub fn validate_push_subscription(endpoint: &str, p256dh: &str, auth: &str) -> Result<()> {
    if endpoint.len() > 2048 {
        return Err(anyhow!("Push endpoint URL too long"));
    }
    let parsed = reqwest::Url::parse(endpoint).map_err(|_| anyhow!("Invalid push endpoint URL"))?;
    if parsed.scheme() != "https" || !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(anyhow!("Push endpoint must be clean https:// URL"));
    }
    if let Some(port) = parsed.port() {
        if port != 443 {
            return Err(anyhow!("Push endpoint must use default HTTPS port 443"));
        }
    }
    let host = parsed
        .host_str()
        .map(|h| h.to_ascii_lowercase())
        .ok_or_else(|| anyhow!("Missing push endpoint host"))?;
    let allowed = host == "fcm.googleapis.com"
        || host == "android.googleapis.com"
        || host == "updates.push.services.mozilla.com"
        || host.ends_with(".push.services.mozilla.com")
        || host.ends_with(".push.apple.com")
        || host.ends_with(".notify.windows.com");
    if !allowed {
        return Err(anyhow!("Unsupported Web Push provider host"));
    }

    let pub_bytes = decode_b64_flexible(p256dh)?;
    if pub_bytes.len() != 65 || PublicKey::from_sec1_bytes(&pub_bytes).is_err() {
        return Err(anyhow!("Invalid P-256 push public key"));
    }
    let auth_bytes = decode_b64_flexible(auth)?;
    if auth_bytes.len() != 16 {
        return Err(anyhow!("Invalid 16-byte push auth secret"));
    }
    Ok(())
}

/// Dedicated HTTPS-only, zero-redirect client for Web Push so a compromised push
/// host can never redirect VAPID-signed POSTs to internal loopback or non-HTTPS URLs.
fn webpush_http_client() -> &'static Client {
    static CLIENT: std::sync::OnceLock<Client> = std::sync::OnceLock::new();
    CLIENT.get_or_init(|| {
        Client::builder()
            .https_only(true)
            .redirect(reqwest::redirect::Policy::none())
            .timeout(std::time::Duration::from_secs(12))
            .build()
            .expect("Failed to construct HTTPS-only Web Push client")
    })
}

/// Sends an encrypted, VAPID-signed Web Push notification to any browser/phone endpoint
/// (Google Android FCM, Apple iOS/macOS Web Push, Mozilla Firefox Autopush).
pub async fn send_webpush(
    _client: &Client,
    vapid: &VapidKeys,
    sub: &PushSubscriptionRecord,
    payload_json: &serde_json::Value,
    urgency: &str,
) -> PushSendOutcome {
    if validate_push_subscription(&sub.endpoint, &sub.p256dh, &sub.auth).is_err() {
        return PushSendOutcome::Failed;
    }
    let Ok(plaintext) = serde_json::to_vec(payload_json) else {
        return PushSendOutcome::Failed;
    };
    let Ok(body) = encrypt_webpush_payload(&sub.p256dh, &sub.auth, &plaintext) else {
        return PushSendOutcome::Failed;
    };
    let Ok(auth_header) = vapid.build_authorization_header(&sub.endpoint) else {
        return PushSendOutcome::Failed;
    };

    let push_client = webpush_http_client();
    match push_client
        .post(&sub.endpoint)
        .header("Authorization", auth_header)
        .header("Content-Encoding", "aes128gcm")
        .header("Content-Type", "application/octet-stream")
        .header("TTL", "3600")
        .header("Urgency", urgency)
        .body(body)
        .timeout(std::time::Duration::from_secs(12))
        .send()
        .await
    {
        Ok(resp) => {
            let status = resp.status();
            if status.is_success() {
                PushSendOutcome::Delivered
            } else if status == StatusCode::GONE || status == StatusCode::NOT_FOUND {
                PushSendOutcome::Gone
            } else {
                let host = reqwest::Url::parse(&sub.endpoint)
                    .ok()
                    .and_then(|u| u.host_str().map(|s| s.to_string()))
                    .unwrap_or_else(|| "push-host".to_string());
                tracing::warn!("Web Push endpoint returned HTTP {} for host {}", status, host);
                PushSendOutcome::Failed
            }
        }
        Err(e) => {
            // Strip secret subscription endpoint URL from transport error logs
            tracing::warn!("Web Push delivery error: {}", e.without_url());
            PushSendOutcome::Failed
        }
    }
}

pub fn is_high_priority_push_event(event: &str, severity: &str) -> bool {
    let ev = event.to_ascii_lowercase();
    let sev = severity.to_ascii_lowercase();
    ev.contains("tornado warning")
        || ev.contains("tornado emergency")
        || ev.contains("severe thunderstorm warning")
        || ev.contains("flash flood warning")
        || ev.contains("extreme wind warning")
        || ev.contains("blizzard warning")
        || ev.contains("ice storm warning")
        || ev.contains("winter storm warning")
        || ev.contains("tornado watch")
        || ev.contains("red flag warning")
        || sev == "extreme"
}

#[cfg(test)]
mod tests {
    use super::*;
    use p256::ecdsa::{signature::Verifier, VerifyingKey};

    #[test]
    fn rfc8291_section5_test_vector_matches_byte_for_byte() {
        // Official RFC 8291 Section 5 worked example values
        let ua_pub = URL_SAFE_NO_PAD
            .decode("BCVxsr7N_eNgVRqvHtD0zTZsEc6-VV-JvLexhqUzORcxaOzi6-AYWXvTBHm4bjyPjs7Vd8pZGH6SRpkNtoIAiw4")
            .unwrap();
        let auth_secret = URL_SAFE_NO_PAD.decode("BTBZMqHH6r4Tts7J_aSIgg").unwrap();
        let as_priv = URL_SAFE_NO_PAD
            .decode("yfWPiYE-n46HLnH0KqZOF1fJJU3MYrct3AELtAQ-oRw")
            .unwrap();
        let salt_vec = URL_SAFE_NO_PAD.decode("DGv6ra1nlYgDCS1FRnbzlw").unwrap();
        let salt: [u8; 16] = salt_vec.try_into().unwrap();
        let as_secret = SecretKey::from_slice(&as_priv).unwrap();
        let plaintext = b"When I grow up, I want to be a watermelon";

        let encrypted =
            encrypt_webpush_deterministic(&ua_pub, &auth_secret, plaintext, &salt, &as_secret)
                .unwrap();

        let expected = URL_SAFE_NO_PAD
            .decode("DGv6ra1nlYgDCS1FRnbzlwAAEABBBP4z9KsN6nGRTbVYI_c7VJSPQTBtkgcy27mlmlMoZIIgDll6e3vCYLocInmYWAmS6TlzAC8wEqKK6PBru3jl7A_yl95bQpu6cVPTpK4Mqgkf1CXztLVBSt2Ks3oZwbuwXPXLWyouBWLVWGNWQexSgSxsj_Qulcy4a-fN")
            .unwrap();

        assert_eq!(encrypted, expected, "RFC 8291 aes128gcm output must match RFC test vector exactly");
    }

    #[test]
    fn vapid_es256_jwt_verifies_cleanly() {
        let secret = generate_p256_secret();
        let pub_b64 = encode_uncompressed_pubkey(&secret.public_key());
        let keys = VapidKeys {
            secret,
            public_key_b64: pub_b64,
        };
        let hdr = keys
            .build_authorization_header("https://web.push.apple.com/QABC123")
            .unwrap();
        assert!(hdr.starts_with("vapid t="));
        let token_part = hdr
            .strip_prefix("vapid t=")
            .unwrap()
            .split(", k=")
            .next()
            .unwrap();
        let segs: Vec<&str> = token_part.split('.').collect();
        assert_eq!(segs.len(), 3);
        let signing_input = format!("{}.{}", segs[0], segs[1]);
        let sig_bytes = URL_SAFE_NO_PAD.decode(segs[2]).unwrap();
        let sig = Signature::from_slice(&sig_bytes).unwrap();
        let verifying_key = VerifyingKey::from(&SigningKey::from(&keys.secret));
        assert!(verifying_key.verify(signing_input.as_bytes(), &sig).is_ok());
    }
}
