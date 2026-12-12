//! Seed tasks: built-in verified Rust exercises + Exercism import.
//! All reference solutions pass `cargo test` (verified at scaffold time).

use std::io::Read;
use std::path::Path;

use anyhow::{Context, Result};

use crate::config::Config;
use crate::store::Store;
use crate::types::{TaskIn, VerifierSpec};
use crate::verifier::verify_admission;

const EXERCISM_TARBALL: &str = "https://codeload.github.com/exercism/rust/tar.gz/refs/heads/main";

pub fn seed_all(store: &Store) -> Result<u32> {
    let mut n = 0;
    for (task_id, difficulty, prompt, reference, tests) in BUILTIN {
        let difficulty = *difficulty;
        let t = TaskIn {
            task_id: Some(task_id.to_string()),
            domain: "rust_code".into(),
            difficulty,
            provenance: "seed".into(),
            eval_split: Some("holdout".into()),
            prompt: prompt.to_string(),
            verifier: VerifierSpec {
                kind: "cargo_test".into(),
                tests: tests.iter().map(|s| s.to_string()).collect(),
                reference: Some(reference.to_string()),
                timeout_s: Some(90),
                extra_deps: None,
                mem_limit: None,
                offline: false,
                required_facts: Vec::new(),
                mode: None,
                package_name: None,
                include_ignored: false,
                edition: None,
            },
            source_url: None,
        };
        store.add_task(&t)?;
        n += 1;
    }
    eprintln!("seed: inserted {n} builtin tasks");
    Ok(n)
}

/// Import Exercism Rust practice exercises (MIT-licensed prompts + tests).
/// Downloads the repo tarball once, then imports every exercise whose
/// reference solution passes its own tests (verifier-first admission).
pub fn seed_exercism(store: &Store, cfg: &Config) -> Result<u32> {
    let cache = format!("{}/exercism", cfg.paths.workdir);
    let tarball = format!("{cache}/rust-main.tar.gz");
    let extract_dir = format!("{cache}/rust-main");

    std::fs::create_dir_all(&extract_dir)?;
    if !Path::new(&tarball).exists() {
        eprintln!("seed: downloading Exercism tarball (one-time)...");
        let resp = ureq::get(EXERCISM_TARBALL)
            .timeout(std::time::Duration::from_secs(300))
            .call()
            .context("downloading exercism/rust tarball")?;
        let mut gzip_data = Vec::new();
        resp.into_reader().read_to_end(&mut gzip_data)?;
        std::fs::write(&tarball, &gzip_data)?;
    }

    if !Path::new(&extract_dir).join("exercises/practice").exists() {
        eprintln!("seed: extracting tarball...");
        let file = std::fs::File::open(&tarball)?;
        let gz = flate2::read::GzDecoder::new(file);
        let mut archive = tar::Archive::new(gz);
        archive.unpack(&cache)?;
    }

    let practice = Path::new(&extract_dir).join("exercises/practice");
    let mut entries: Vec<_> = std::fs::read_dir(&practice)?
        .filter_map(|e| e.ok())
        .filter(|e| e.path().is_dir())
        .collect();
    entries.sort_by_key(|e| e.file_name());

    let mut imported = 0u32;
    let mut skipped = 0u32;
    for entry in entries {
        let slug = entry.file_name().to_string_lossy().into_owned();
        match import_exercise(store, cfg, &slug, &entry.path()) {
            Ok(true) => imported += 1,
            Ok(false) => skipped += 1,
            Err(e) => {
                eprintln!("seed: {slug}: error: {e:#}");
                skipped += 1;
            }
        }
    }
    eprintln!("seed: exercism imported {imported}, skipped {skipped}");
    Ok(imported)
}

fn import_exercise(store: &Store, cfg: &Config, slug: &str, ex_dir: &Path) -> Result<bool> {
    let instructions = ex_dir.join(".docs/instructions.md");
    let example = ex_dir.join(".meta/example.rs");
    if !instructions.exists() || !example.exists() {
        return Ok(false);
    }
    let prompt = std::fs::read_to_string(&instructions)?;
    let reference = std::fs::read_to_string(&example)?;

    let tests_dir = ex_dir.join("tests");
    let mut tests = Vec::new();
    if tests_dir.is_dir() {
        let mut files: Vec<_> = std::fs::read_dir(&tests_dir)?
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().is_some_and(|x| x == "rs"))
            .collect();
        files.sort_by_key(|e| e.file_name());
        for f in files {
            tests.push(std::fs::read_to_string(f.path())?);
        }
    }
    if tests.is_empty() {
        return Ok(false);
    }

    let cargo_toml = std::fs::read_to_string(ex_dir.join("Cargo.toml")).unwrap_or_default();
    let package_name = cargo_toml_regex(&cargo_toml, r#"name\s*=\s*"([^"]+)"#)
        .unwrap_or_else(|| slug.replace('-', "_"));
    let edition = cargo_toml_regex(&cargo_toml, r#"edition\s*=\s*"([^"]+)"#);
    let extra_deps = deps_section(&cargo_toml);

    let task_id = format!("exo_{slug}");
    if store.get_state(&format!("imported_{task_id}"))?.is_some() {
        return Ok(false); // already imported
    }

    let t = TaskIn {
        task_id: Some(task_id.clone()),
        domain: "rust_code".into(),
        difficulty: 2,
        provenance: "exercism".into(),
        eval_split: None, // train-eligible; holdout stays the builtin seeds
        prompt,
        verifier: VerifierSpec {
            kind: "cargo_test".into(),
            tests,
            reference: Some(reference),
            timeout_s: Some(120),
            extra_deps,
            mem_limit: Some("1g".into()),
            offline: false,
            required_facts: Vec::new(),
            mode: None,
            package_name: Some(package_name),
            include_ignored: true, // Exercism ignores tests beyond the first
            edition,
        },
        source_url: Some(format!(
            "https://github.com/exercism/rust/tree/main/exercises/practice/{slug}"
        )),
    };

    // Verifier-first admission: reference must pass its own tests.
    let res = verify_admission(&t, cfg, &cfg.paths.workdir);
    if !res.passed {
        eprintln!("seed: {slug}: rejected (verifier failed on reference)");
        return Ok(false);
    }
    store.add_task(&t)?;
    store.set_state(&format!("imported_{task_id}"), "1")?;
    Ok(true)
}

fn cargo_toml_regex(text: &str, pattern: &str) -> Option<String> {
    regex::Regex::new(pattern)
        .ok()?
        .captures(text)
        .map(|c| c[1].to_string())
}

/// Extract the [dependencies] section body (crates.io deps only).
fn deps_section(cargo_toml: &str) -> Option<String> {
    let start = cargo_toml.find("[dependencies]")?;
    let rest = &cargo_toml[start + "[dependencies]".len()..];
    let end = rest.find('[').unwrap_or(rest.len());
    let deps = rest[..end].trim();
    if deps.is_empty() {
        None
    } else {
        Some(deps.to_string())
    }
}

/// (task_id, difficulty, prompt, reference_solution, tests)
pub const BUILTIN: &[(&str, i64, &str, &str, &[&str])] = &[
    (
        "seed_sum_even", 1,
        "Implement a function `sum_even(numbers: &[i32]) -> i32` that returns the \
sum of all even numbers in the slice. Return 0 for an empty slice.",
        "pub fn sum_even(numbers: &[i32]) -> i32 {\n\
         \x20   numbers.iter().copied().filter(|n| n % 2 == 0).sum()\n}\n",
        &["#[test]\nfn basics() {\n\
           \x20   assert_eq!(solution::sum_even(&[1, 2, 3, 4]), 6);\n\
           \x20   assert_eq!(solution::sum_even(&[]), 0);\n\
           \x20   assert_eq!(solution::sum_even(&[-2, -3]), -2);\n}\n"],
    ),
    (
        "seed_fizzbuzz", 1,
        "Implement `fizz_buzz(n: u32) -> String` returning the classic FizzBuzz \
string for n (1..=159). 'Fizz' for multiples of 3, 'Buzz' for 5, \
'FizzBuzz' for both, otherwise the number as a string.",
        "pub fn fizz_buzz(n: u32) -> String {\n\
         \x20   match (n % 3, n % 5) {\n\
         \x20       (0, 0) => \"FizzBuzz\".into(),\n\
         \x20       (0, _) => \"Fizz\".into(),\n\
         \x20       (_, 0) => \"Buzz\".into(),\n\
         \x20       _ => n.to_string(),\n\
         \x20   }\n}\n",
        &["#[test]\nfn fb() {\n\
           \x20   assert_eq!(solution::fizz_buzz(3), \"Fizz\");\n\
           \x20   assert_eq!(solution::fizz_buzz(5), \"Buzz\");\n\
           \x20   assert_eq!(solution::fizz_buzz(15), \"FizzBuzz\");\n\
           \x20   assert_eq!(solution::fizz_buzz(8), \"8\");\n}\n"],
    ),
    (
        "seed_reverse_words", 2,
        "Implement `reverse_words(s: &str) -> String` that reverses the order of \
whitespace-separated words, collapsing multiple spaces and trimming. \
Example: \"  hello   world \" -> \"world hello\".",
        "pub fn reverse_words(s: &str) -> String {\n\
         \x20   s.split_whitespace().rev().collect::<Vec<_>>().join(\" \")\n}\n",
        &["#[test]\nfn rw() {\n\
           \x20   assert_eq!(solution::reverse_words(\"  hello   world \"), \"world hello\");\n\
           \x20   assert_eq!(solution::reverse_words(\"single\"), \"single\");\n\
           \x20   assert_eq!(solution::reverse_words(\"\"), \"\");\n}\n"],
    ),
    (
        "seed_fib_memo", 2,
        "Implement `fib(n: u64) -> u128` computing the n-th Fibonacci number \
(fib(0)=0, fib(1)=1) efficiently for n up to 150 without recursion \
stack overflow.",
        "pub fn fib(n: u64) -> u128 {\n\
         \x20   let (mut a, mut b) = (0u128, 1u128);\n\
         \x20   for _ in 0..n {\n\
         \x20       let t = a.wrapping_add(b);\n\
         \x20       a = b;\n\
         \x20       b = t;\n\
         \x20   }\n\
         \x20   a\n}\n",
        &["#[test]\nfn fb() {\n\
           \x20   assert_eq!(solution::fib(0), 0);\n\
           \x20   assert_eq!(solution::fib(1), 1);\n\
           \x20   assert_eq!(solution::fib(10), 55);\n\
           \x20   assert_eq!(solution::fib(90), 2880067194370816120);\n}\n"],
    ),
    (
        "seed_two_sum", 2,
        "Implement `two_sum(nums: &[i32], target: i32) -> Option<(usize, usize)>` \
returning indices of the two values adding to target, or None. \
O(n) time expected.",
        "use std::collections::HashMap;\n\n\
         pub fn two_sum(nums: &[i32], target: i32) -> Option<(usize, usize)> {\n\
         \x20   let mut seen: HashMap<i32, usize> = HashMap::new();\n\
         \x20   for (i, x) in nums.iter().enumerate() {\n\
         \x20       if let Some(j) = seen.get(&(target - x)) {\n\
         \x20           return Some((*j, i));\n\
         \x20       }\n\
         \x20       seen.insert(*x, i);\n\
         \x20   }\n\
         \x20   None\n}\n",
        &["#[test]\nfn ts() {\n\
           \x20   assert_eq!(solution::two_sum(&[2, 7, 11, 15], 9), Some((0, 1)));\n\
           \x20   assert_eq!(solution::two_sum(&[3, 3], 6), Some((0, 1)));\n\
           \x20   assert_eq!(solution::two_sum(&[1, 2], 100), None);\n}\n"],
    ),
    (
        "seed_valid_parens", 2,
        "Implement `balanced(s: &str) -> bool` returning true if the braces \
'()', '[]', '{}' in s are properly balanced and nested.",
        "pub fn balanced(s: &str) -> bool {\n\
         \x20   let mut stack: Vec<char> = Vec::new();\n\
         \x20   for c in s.chars() {\n\
         \x20       match c {\n\
         \x20           '(' | '[' | '{' => stack.push(c),\n\
         \x20           ')' | ']' | '}' => {\n\
         \x20               let open = match c {\n\
         \x20                   ')' => '(',\n\
         \x20                   ']' => '[',\n\
         \x20                   _ => '{',\n\
         \x20               };\n\
         \x20               if stack.pop() != Some(open) {\n\
         \x20                   return false;\n\
         \x20               }\n\
         \x20           }\n\
         \x20           _ => {}\n\
         \x20       }\n\
         \x20   }\n\
         \x20   stack.is_empty()\n}\n",
        &["#[test]\nfn bp() {\n\
           \x20   assert!(solution::balanced(\"([]{})\"));\n\
           \x20   assert!(!solution::balanced(\"([)]\"));\n\
           \x20   assert!(!solution::balanced(\"(\"));\n\
           \x20   assert!(solution::balanced(\"\"));\n}\n"],
    ),
    (
        "seed_group_anagrams", 3,
        "Implement `group_anagrams(words: &[String]) -> Vec<Vec<String>>` \
grouping words that are anagrams of each other. Groups may be in any \
order; words within a group sorted alphabetically.",
        "use std::collections::HashMap;\n\n\
         pub fn group_anagrams(words: &[String]) -> Vec<Vec<String>> {\n\
         \x20   let mut map: HashMap<String, Vec<String>> = HashMap::new();\n\
         \x20   for w in words {\n\
         \x20       let mut key: Vec<char> = w.chars().collect();\n\
         \x20       key.sort();\n\
         \x20       map.entry(key.into_iter().collect()).or_default().push(w.clone());\n\
         \x20   }\n\
         \x20   let mut out: Vec<Vec<String>> = map.into_values().map(|mut v| {\n\
         \x20       v.sort();\n\
         \x20       v\n\
         \x20   }).collect();\n\
         \x20   out.sort();\n\
         \x20   out\n}\n",
        &["#[test]\nfn ga() {\n\
           \x20   let input: Vec<String> = [\"eat\", \"tea\", \"tan\", \"ate\", \"nat\", \"bat\"]\n\
           \x20       .iter().map(|s| s.to_string()).collect();\n\
           \x20   let groups = solution::group_anagrams(&input);\n\
           \x20   assert!(groups.contains(&vec![\"ate\".to_string(), \"eat\".to_string(), \"tea\".to_string()]));\n\
           \x20   assert!(groups.contains(&vec![\"nat\".to_string(), \"tan\".to_string()]));\n\
           \x20   assert!(groups.contains(&vec![\"bat\".to_string()]));\n}\n"],
    ),
    (
        "seed_lru_cache", 3,
        "Implement a simple `LRUCache` struct with `new(capacity: usize)`, \
`get(&mut self, key: i32) -> Option<&i32>` and \
`put(&mut self, key: i32, value: i32)` evicting the least recently \
used item when over capacity. Use a Vec-based implementation \
(no external crates).",
        "pub struct LRUCache {\n\
         \x20   capacity: usize,\n\
         \x20   entries: Vec<(i32, i32)>, // front = most recent\n}\n\n\
         impl LRUCache {\n\
         \x20   pub fn new(capacity: usize) -> Self {\n\
         \x20       LRUCache { capacity, entries: Vec::new() }\n\
         \x20   }\n\
         \x20   pub fn get(&mut self, key: i32) -> Option<&i32> {\n\
         \x20       if let Some(pos) = self.entries.iter().position(|(k, _)| *k == key) {\n\
         \x20           let item = self.entries.remove(pos);\n\
         \x20           self.entries.insert(0, item);\n\
         \x20       }\n\
         \x20       self.entries.first().filter(|(k, _)| *k == key).map(|(_, v)| v)\n\
         \x20   }\n\
         \x20   pub fn put(&mut self, key: i32, value: i32) {\n\
         \x20       self.entries.retain(|(k, _)| *k != key);\n\
         \x20       self.entries.insert(0, (key, value));\n\
         \x20       if self.entries.len() > self.capacity {\n\
         \x20           self.entries.pop();\n\
         \x20       }\n\
         \x20   }\n}\n",
        &["#[test]\nfn lru() {\n\
           \x20   let mut c = solution::LRUCache::new(2);\n\
           \x20   c.put(1, 10);\n\
           \x20   c.put(2, 20);\n\
           \x20   assert_eq!(c.get(1), Some(&10));\n\
           \x20   c.put(3, 30); // evicts 2\n\
           \x20   assert_eq!(c.get(2), None);\n\
           \x20   assert_eq!(c.get(3), Some(&30));\n}\n"],
    ),
];
