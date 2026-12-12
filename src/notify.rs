//! Notifications: optional ntfy push for daily/weekly review.

use anyhow::Result;

use crate::config::Config;

pub fn notify(cfg: &Config, title: &str, message: &str) {
    let topic = cfg.notify.ntfy_topic.trim();
    if topic.is_empty() {
        eprintln!("[notify] {title}: {message}");
        return;
    }
    let url = format!("https://ntfy.sh/{topic}");
    let result = ureq::post(&url)
        .timeout(std::time::Duration::from_secs(10))
        .set("Title", title)
        .set("Priority", "default")
        .send_string(message);
    if let Err(e) = result {
        eprintln!("notify failed: {e}");
    }
}

#[allow(dead_code)]
fn _unused() -> Result<()> {
    Ok(())
}
