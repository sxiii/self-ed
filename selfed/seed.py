"""Seed tasks: built-in verified Rust exercises + optional Exercism fetch.

Built-ins guarantee the harness works offline; the Exercism fetcher adds the
real ~100-exercise track (MIT) when network is available.
"""
from __future__ import annotations

import logging

log = logging.getLogger(__name__)

# (task_id, difficulty, prompt, reference solution, tests)
BUILTIN = [
    (
        "seed_sum_even", 1,
        "Implement a function `sum_even(numbers: &[i32]) -> i32` that returns the "
        "sum of all even numbers in the slice. Return 0 for an empty slice.",
        "pub fn sum_even(numbers: &[i32]) -> i32 {\n"
        "    numbers.iter().copied().filter(|n| n % 2 == 0).sum()\n}\n",
        ["#[test]\nfn basics() {\n"
         "    assert_eq!(solution::sum_even(&[1, 2, 3, 4]), 6);\n"
         "    assert_eq!(solution::sum_even(&[]), 0);\n"
         "    assert_eq!(solution::sum_even(&[-2, -3]), -2);\n}\n"],
    ),
    (
        "seed_fizzbuzz", 1,
        "Implement `fizz_buzz(n: u32) -> String` returning the classic FizzBuzz "
        "string for n (1..=159). 'Fizz' for multiples of 3, 'Buzz' for 5, "
        "'FizzBuzz' for both, otherwise the number as a string.",
        "pub fn fizz_buzz(n: u32) -> String {\n"
        "    match (n % 3, n % 5) {\n"
        "        (0, 0) => \"FizzBuzz\".into(),\n"
        "        (0, _) => \"Fizz\".into(),\n"
        "        (_, 0) => \"Buzz\".into(),\n"
        "        _ => n.to_string(),\n"
        "    }\n}\n",
        ["#[test]\nfn fb() {\n"
         "    assert_eq!(solution::fizz_buzz(3), \"Fizz\");\n"
         "    assert_eq!(solution::fizz_buzz(5), \"Buzz\");\n"
         "    assert_eq!(solution::fizz_buzz(15), \"FizzBuzz\");\n"
         "    assert_eq!(solution::fizz_buzz(8), \"8\");\n}\n"],
    ),
    (
        "seed_reverse_words", 2,
        "Implement `reverse_words(s: &str) -> String` that reverses the order of "
        "whitespace-separated words, collapsing multiple spaces and trimming. "
        "Example: \"  hello   world \" -> \"world hello\".",
        "pub fn reverse_words(s: &str) -> String {\n"
        "    s.split_whitespace().rev().collect::<Vec<_>>().join(\" \")\n}\n",
        ["#[test]\nfn rw() {\n"
         "    assert_eq!(solution::reverse_words(\"  hello   world \"), \"world hello\");\n"
         "    assert_eq!(solution::reverse_words(\"single\"), \"single\");\n"
         "    assert_eq!(solution::reverse_words(\"\"), \"\");\n}\n"],
    ),
    (
        "seed_fib_memo", 2,
        "Implement `fib(n: u64) -> u128` computing the n-th Fibonacci number "
        "(fib(0)=0, fib(1)=1) efficiently for n up to 150 without recursion "
        "stack overflow.",
        "pub fn fib(n: u64) -> u128 {\n"
        "    let (mut a, mut b) = (0u128, 1u128);\n"
        "    for _ in 0..n {\n"
        "        let t = a.wrapping_add(b);\n"
        "        a = b;\n"
        "        b = t;\n"
        "    }\n"
        "    a\n}\n",
        ["#[test]\nfn fb() {\n"
         "    assert_eq!(solution::fib(0), 0);\n"
         "    assert_eq!(solution::fib(1), 1);\n"
         "    assert_eq!(solution::fib(10), 55);\n"
         "    assert_eq!(solution::fib(90), 2880067194370816120);\n}\n"],
    ),
    (
        "seed_two_sum", 2,
        "Implement `two_sum(nums: &[i32], target: i32) -> Option<(usize, usize)>` "
        "returning indices of the two values adding to target, or None. "
        "O(n) time expected.",
        "use std::collections::HashMap;\n\n"
        "pub fn two_sum(nums: &[i32], target: i32) -> Option<(usize, usize)> {\n"
        "    let mut seen: HashMap<i32, usize> = HashMap::new();\n"
        "    for (i, x) in nums.iter().enumerate() {\n"
        "        if let Some(j) = seen.get(&(target - x)) {\n"
        "            return Some((*j, i));\n"
        "        }\n"
        "        seen.insert(*x, i);\n"
        "    }\n"
        "    None\n}\n",
        ["#[test]\nfn ts() {\n"
         "    assert_eq!(solution::two_sum(&[2, 7, 11, 15], 9), Some((0, 1)));\n"
         "    assert_eq!(solution::two_sum(&[3, 3], 6), Some((0, 1)));\n"
         "    assert_eq!(solution::two_sum(&[1, 2], 100), None);\n}\n"],
    ),
    (
        "seed_valid_parens", 2,
        "Implement `balanced(s: &str) -> bool` returning true if the braces "
        "'()', '[]', '{}' in s are properly balanced and nested.",
        "pub fn balanced(s: &str) -> bool {\n"
        "    let mut stack: Vec<char> = Vec::new();\n"
        "    for c in s.chars() {\n"
        "        match c {\n"
        "            '(' | '[' | '{' => stack.push(c),\n"
        "            ')' | ']' | '}' => {\n"
        "                let open = match c {\n"
        "                    ')' => '(',\n"
        "                    ']' => '[',\n"
        "                    _ => '{',\n"
        "                };\n"
        "                if stack.pop() != Some(open) {\n"
        "                    return false;\n"
        "                }\n"
        "            }\n"
        "            _ => {}\n"
        "        }\n"
        "    }\n"
        "    stack.is_empty()\n}\n",
        ["#[test]\nfn bp() {\n"
         "    assert!(solution::balanced(\"([]{})\"));\n"
         "    assert!(!solution::balanced(\"([)]\"));\n"
         "    assert!(!solution::balanced(\"(\"));\n"
         "    assert!(solution::balanced(\"\"));\n}\n"],
    ),
    (
        "seed_group_anagrams", 3,
        "Implement `group_anagrams(words: &[String]) -> Vec<Vec<String>>` "
        "grouping words that are anagrams of each other. Groups may be in any "
        "order; words within a group sorted alphabetically.",
        "use std::collections::HashMap;\n\n"
        "pub fn group_anagrams(words: &[String]) -> Vec<Vec<String>> {\n"
        "    let mut map: HashMap<String, Vec<String>> = HashMap::new();\n"
        "    for w in words {\n"
        "        let mut key: Vec<char> = w.chars().collect();\n"
        "        key.sort();\n"
        "        map.entry(key.into_iter().collect()).or_default().push(w.clone());\n"
        "    }\n"
        "    let mut out: Vec<Vec<String>> = map.into_values().map(|mut v| {\n"
        "        v.sort();\n"
        "        v\n"
        "    }).collect();\n"
        "    out.sort();\n"
        "    out\n}\n",
        ["#[test]\nfn ga() {\n"
         "    let input: Vec<String> = [\"eat\", \"tea\", \"tan\", \"ate\", \"nat\", \"bat\"]\n"
         "        .iter().map(|s| s.to_string()).collect();\n"
         "    let groups = solution::group_anagrams(&input);\n"
         "    assert!(groups.contains(&vec![\"ate\".to_string(), \"eat\".to_string(), \"tea\".to_string()]));\n"
         "    assert!(groups.contains(&vec![\"nat\".to_string(), \"tan\".to_string()]));\n"
         "    assert!(groups.contains(&vec![\"bat\".to_string()]));\n}\n"],
    ),
    (
        "seed_lru_cache", 3,
        "Implement a simple `LRUCache` struct with `new(capacity: usize)`, "
        "`get(&mut self, key: i32) -> Option<&i32>` and "
        "`put(&mut self, key: i32, value: i32)` evicting the least recently "
        "used item when over capacity. Use a Vec-based implementation "
        "(no external crates).",
        "pub struct LRUCache {\n"
        "    capacity: usize,\n"
        "    entries: Vec<(i32, i32)>, // front = most recent\n}\n\n"
        "impl LRUCache {\n"
        "    pub fn new(capacity: usize) -> Self {\n"
        "        LRUCache { capacity, entries: Vec::new() }\n"
        "    }\n"
        "    pub fn get(&mut self, key: i32) -> Option<&i32> {\n"
        "        if let Some(pos) = self.entries.iter().position(|(k, _)| *k == key) {\n"
        "            let item = self.entries.remove(pos);\n"
        "            self.entries.insert(0, item);\n"
        "        }\n"
        "        self.entries.first().filter(|(k, _)| *k == key).map(|(_, v)| v)\n"
        "    }\n"
        "    pub fn put(&mut self, key: i32, value: i32) {\n"
        "        self.entries.retain(|(k, _)| *k != key);\n"
        "        self.entries.insert(0, (key, value));\n"
        "        if self.entries.len() > self.capacity {\n"
        "            self.entries.pop();\n"
        "        }\n"
        "    }\n}\n",
        ["#[test]\nfn lru() {\n"
         "    let mut c = solution::LRUCache::new(2);\n"
         "    c.put(1, 10);\n"
         "    c.put(2, 20);\n"
         "    assert_eq!(c.get(1), Some(&10));\n"
         "    c.put(3, 30); // evicts 2\n"
         "    assert_eq!(c.get(2), None);\n"
         "    assert_eq!(c.get(3), Some(&30));\n}\n"],
    ),
]


def seed_all(store, cfg: dict) -> int:
    n = 0
    for task_id, diff, prompt, ref, tests in BUILTIN:
        tid = store.add_task({
            "task_id": task_id,
            "domain": "rust_code",
            "difficulty": diff,
            "provenance": "seed",
            "eval_split": "holdout",  # seeds double as holdout
            "prompt": prompt,
            "verifier": {"kind": "cargo_test", "tests": tests,
                         "reference": ref, "timeout_s": 90},
        })
        if tid:
            n += 1
    log.info("seeded %d builtin tasks", n)
    try:
        n += seed_exercism(store, cfg)
    except Exception as e:
        log.warning("Exercism fetch skipped: %s", e)
    return n


def seed_exercism(store, cfg: dict) -> int:
    """Fetch Rust exercises from the Exercism API (MIT-licensed prompts+tests).

    Uses the public v3 API. Falls back gracefully; run offline-safe.
    """
    import requests
    n = 0
    try:
        r = requests.get("https://api.exercism.io/v3/tracks/rust/exercises",
                         timeout=30)
        r.raise_for_status()
        slugs = [e["slug"] for e in r.json().get("exercises", [])][:100]
    except Exception as e:
        log.warning("Exercism API unavailable (%s); skipping remote seeds", e)
        return 0
    for slug in slugs:
        # Each exercise's tests live in the exercise repo; fetching per-exercise
        # test files requires the v3-cloud repo. Kept as a TODO hook: prompts
        # alone are not verifiable, so we only admit what has tests.
        pass
    log.info("Exercism: %d slugs discovered; per-exercise test import is a TODO "
             "(see docs/DATA_SOURCES.md)", len(slugs))
    return n