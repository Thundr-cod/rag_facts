//! Medicine-dose guardrails that don't depend on the chat model behaving. A small model read the
//! wrong row of a dosing chart ("4-year-old (24-35 lbs): 160 mg") and worked doses out itself, so
//! for dose questions the launcher:
//! 1. asks for a child's weight when the question names none (charts go by weight),
//! 2. prints the dose lines of the source excerpts word for word, to check the answer against,
//! 3. flags every amount in the answer that no source contains (worked out by the AI).

use crate::rag::expand_brands;

const MEDICINE_WORDS: &[&str] = &[
    "medicine", "medicines", "medication", "medications", "drug", "drugs", "pill", "pills", "tablet", "tablets",
    "syrup", "drops", "antibiotic", "antibiotics", "acetaminophen", "paracetamol", "ibuprofen", "aspirin",
    "naproxen", "amoxicillin", "diphenhydramine", "cetirizine", "loratadine", "loperamide", "pseudoephedrine",
    "dextromethorphan", "guaifenesin", "famotidine", "omeprazole", "naloxone", "epinephrine", "adrenaline",
    "dimenhydrinate", "ors", "rehydration", "zinc", "iron", "metronidazole", "cotrimoxazole", "penicillin",
];
const DOSE_WORDS: &[&str] = &[
    "dose", "doses", "dosage", "dosing", "mg", "ml", "milligram", "milligrams", "milliliter", "milliliters",
    "millilitre", "millilitres", "teaspoon", "teaspoons", "tsp", "give", "take", "much", "many", "often", "strength",
];
const CHILD_WORDS: &[&str] = &[
    "child", "children", "children's", "kid", "kids", "son", "daughter", "baby", "babies", "infant", "infants",
    "toddler", "boy", "girl", "yo",
];
const AGE_PHRASES: &[&str] = &["year old", "years old", "yr old", "yrs old", "month old", "months old", "year-old", "month-old"];
const WEIGHT_UNITS: &[&str] = &["lb", "lbs", "pound", "pounds", "kg", "kgs", "kilo", "kilos", "kilogram", "kilograms"];
const AMOUNT_UNITS: &[&str] = &[
    "mg", "ml", "milligram", "milligrams", "milliliter", "milliliters", "millilitre", "millilitres", "tablet",
    "tablets", "tsp", "teaspoon", "teaspoons", "mcg", "g",
];

fn words(text: &str) -> Vec<String> {
    text.split(|c: char| !(c.is_alphanumeric() || c == '\'' || c == '.'))
        .map(|w| w.trim_matches('.').to_lowercase())
        .filter(|w| !w.is_empty())
        .collect()
}

/// A question about how much of a medicine to give or take.
pub fn is_dose_question(question: &str) -> bool {
    let w = words(&expand_brands(question));
    w.iter().any(|x| MEDICINE_WORDS.contains(&x.as_str())) && w.iter().any(|x| DOSE_WORDS.contains(&x.as_str()))
}

/// The text names a medicine and an amount of something ("ibuprofen ... 100 mg").
pub fn gives_dose(text: &str) -> bool {
    !amounts(text, AMOUNT_UNITS).is_empty() && words(&expand_brands(text)).iter().any(|x| MEDICINE_WORDS.contains(&x.as_str()))
}

/// The question is about a child (where doses go by weight).
pub fn about_child(question: &str) -> bool {
    let lower = question.to_lowercase();
    words(question).iter().any(|x| CHILD_WORDS.contains(&x.as_str())) || AGE_PHRASES.iter().any(|p| lower.contains(p))
}

/// Number-unit pairs in a text: "7.5 mL", "240mg", "½ tablet" is skipped (no digit). (number, unit)
fn amounts(text: &str, units: &[&str]) -> Vec<(String, String)> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = vec![];
    let mut i = 0;
    while i < chars.len() {
        if !chars[i].is_ascii_digit() || (i > 0 && (chars[i - 1].is_alphanumeric() || chars[i - 1] == '.')) {
            i += 1;
            continue;
        }
        let start = i;
        while i < chars.len() && (chars[i].is_ascii_digit() || (chars[i] == '.' && chars.get(i + 1).is_some_and(char::is_ascii_digit))) {
            i += 1;
        }
        let number: String = chars[start..i].iter().collect();
        let mut j = i;
        while j < chars.len() && chars[j] == ' ' {
            j += 1;
        }
        let ustart = j;
        while j < chars.len() && chars[j].is_alphabetic() {
            j += 1;
        }
        let unit: String = chars[ustart..j].iter().collect::<String>().to_lowercase();
        if units.contains(&unit.as_str()) {
            out.push((number, unit));
        }
    }
    out
}

/// Whether the text gives a body weight ("40 lb", "18kg").
pub fn has_weight(text: &str) -> bool {
    !amounts(text, WEIGHT_UNITS).is_empty()
}

/// A typed weight as "40 lb" / "18 kg"; Err(true) for a bare number (unit missing), Err(false) for
/// anything else (skipped).
pub fn parse_weight(input: &str) -> Result<String, bool> {
    let t = input.trim();
    if let Some((n, u)) = amounts(t, WEIGHT_UNITS).into_iter().next() {
        let unit = if u.starts_with('k') { "kg" } else { "lb" };
        return Ok(format!("{n} {unit}"));
    }
    Err(!t.is_empty() && t.chars().all(|c| c.is_ascii_digit() || c == '.'))
}

/// "7.5" and "7.50" are the same amount; "240" and "240.0" too.
fn norm(n: &str) -> String {
    if n.contains('.') {
        n.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        n.to_string()
    }
}

/// Every number in a text, normalised.
fn numbers(text: &str) -> std::collections::HashSet<String> {
    let mut out = std::collections::HashSet::new();
    let mut cur = String::new();
    for c in text.chars().chain([' ']) {
        if c.is_ascii_digit() || (c == '.' && !cur.is_empty()) {
            cur.push(c);
        } else if !cur.is_empty() {
            out.insert(norm(cur.trim_end_matches('.')));
            cur.clear();
        }
    }
    out
}

/// Amounts in the answer ("7.5 mL") whose number appears in none of the sources: the AI worked
/// them out (or made them up). In answer order, without repeats.
pub fn ungrounded(answer: &str, sources: &[&str]) -> Vec<String> {
    let known: std::collections::HashSet<String> = sources.iter().flat_map(|s| numbers(s)).collect();
    let mut out: Vec<String> = vec![];
    for (n, u) in amounts(answer, AMOUNT_UNITS) {
        let shown = format!("{n} {u}");
        if !known.contains(&norm(&n)) && !out.contains(&shown) {
            out.push(shown);
        }
    }
    out
}

/// The dose-bearing part of an excerpt, word for word: from a little before its first amount to
/// a little after its last, at most `max` characters, on one line. None if it gives no amounts.
pub fn dose_lines(text: &str, max: usize) -> Option<String> {
    // Without the "# title / ## section" lines (the label already names them).
    let body: Vec<&str> = text.lines().filter(|l| !l.starts_with("# ") && !l.starts_with("## ")).collect();
    let flat = body.join(" ").split_whitespace().collect::<Vec<_>>().join(" ");
    let chars: Vec<char> = flat.chars().collect();
    let lower: Vec<char> = flat.to_lowercase().chars().collect();
    let found = amounts(&flat, AMOUNT_UNITS);
    if found.is_empty() || lower.len() != chars.len() {
        return None;
    }
    // Positions of the amounts: search each "number" in order.
    let (mut first, mut last, mut from) = (usize::MAX, 0, 0);
    for (n, _) in &found {
        let s: String = chars[from..].iter().collect();
        if let Some(byte) = s.find(n.as_str()) {
            let pos = from + s[..byte].chars().count();
            first = first.min(pos);
            last = pos + n.chars().count();
            from = last;
        }
    }
    if first == usize::MAX {
        return None;
    }
    // A dosing chart ("children 3 to 7 years: 250 mg") beats the first amount on the page ("comes
    // in: 300 to 500 mg tablets"): start at the first age or weight that has an amount right after.
    // A row with a colon ("adults: 200 to 400 mg") beats prose ("40 mg/kg a day for adults").
    let text_lower: String = lower.iter().collect();
    let row = |colon: bool| {
        ["year", "month", " lb", " kg", "adult", "weigh"].iter().filter_map(|w| {
            let mut at = 0;
            while let Some(b) = text_lower[at..].find(w) {
                let pos = text_lower[..at + b].chars().count();
                let after: String = chars[pos..(pos + 40).min(chars.len())].iter().collect();
                let has_colon = after.find(':').is_some_and(|c| after[..c].chars().count() <= 20);
                if (!colon || has_colon) && !amounts(&after, AMOUNT_UNITS).is_empty() {
                    return Some(pos);
                }
                at += b + w.len();
            }
            None
        }).min()
    };
    let start = match row(true).or_else(|| row(false)) {
        Some(pos) => pos.saturating_sub(60),
        None => first.saturating_sub(80),
    };
    let end = (last + 60).min(chars.len()).min(start + max);
    let mut out: String = chars[start..end].iter().collect();
    if start > 0 {
        out = format!("…{}", out.trim_start());
    }
    if end < chars.len() {
        out = format!("{}…", out.trim_end());
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spots_dose_questions_about_children() {
        assert!(is_dose_question("how much tylenol can I give a 4 yr old"));
        assert!(is_dose_question("what dose of ibuprofen for an adult"));
        assert!(is_dose_question("what if I only have regular strength and not children's tylenol"));
        assert!(!is_dose_question("who was the king of france"));
        assert!(!is_dose_question("how much water to plant tomatoes"), "no medicine");
        assert!(about_child("how much tylenol can I give a 4 yr old"));
        assert!(about_child("dose for my son"));
        assert!(!about_child("what dose of ibuprofen for an adult"));
        assert!(gives_dose("Ibuprofen also works: typically 100 mg every 6-8 hours."));
        assert!(!gives_dose("Give acetaminophen (Tylenol) to lower the fever."), "no amount");
        assert!(!gives_dose("Plant a plot of 100 square feet."));
    }

    #[test]
    fn reads_weights() {
        assert!(has_weight("my son weighs 40 lbs") && has_weight("18kg") && !has_weight("4 yr old"));
        assert_eq!(parse_weight("40 lbs"), Ok("40 lb".into()));
        assert_eq!(parse_weight(" 18.5 kg "), Ok("18.5 kg".into()));
        assert_eq!(parse_weight("40"), Err(true), "unit missing");
        assert_eq!(parse_weight(""), Err(false));
        assert_eq!(parse_weight("no idea"), Err(false));
    }

    #[test]
    fn flags_amounts_no_source_gives() {
        let sources = ["Children 36-47 lbs: 240 mg (7.50 mL). Children's formula: 160 mg per 5 mL."];
        assert_eq!(ungrounded("Give 240 mg, which is 7.5 mL.", &sources), Vec::<String>::new());
        assert_eq!(ungrounded("Give 9 mL, or 288mg; then 9 mL again. 4 year old.", &sources), ["9 ml", "288 mg"]);
        assert_eq!(ungrounded("No amounts here.", &[]), Vec::<String>::new());
        assert_eq!(ungrounded("Give 250 mg.", &[]), ["250 mg"]);
    }

    #[test]
    fn shows_the_dose_part_of_an_excerpt() {
        let text = "# Where There Is No Doctor\n## Green pages\nAcetaminophen is safer for children than aspirin. Dosage: children 3 to 7 years: half a tablet (250 mg) 4 times a day. Do not give more than 4 doses.";
        let lines = dose_lines(text, 300).unwrap();
        assert!(lines.contains("half a tablet (250 mg)") && !lines.contains("# Where"), "{lines}");
        // Where There Is No Doctor: the chart rows, not the "comes in" line far before them.
        let wtnd = format!(
            "# Where There Is No Doctor\n…comes in: 300 to 500 mg tablets, syrups\n\n{} Dosage of acetaminophen. In each dose give:\n\nadults: 500 mg to 1 g (1 to 2 tablets) children 8 to 12 years: 375 mg (¾ tablet) children 3 to 7 years: 250 mg (½ tablet) children 1 year to 2 years: 125 mg (¼ tablet)",
            "Acetaminophen is safer for children than aspirin. ".repeat(6)
        );
        let lines = dose_lines(&wtnd, 320).unwrap();
        assert!(lines.contains("children 3 to 7 years: 250 mg (½ tablet)") && !lines.contains("comes in"), "{lines}");
        // Ibuprofen in Where There Is No Doctor: the "adults:" row, not "40 mg/kg a day for adults".
        let ibu = "Take it every 6 to 8 hours. Do not take more than 3200 mg a day for adults or more than 40 mg/kg a day for children. Always take it with food. In each dose give: adults: 200 to 400 mg (1 to 2 200-mg tablets) children 6 to 11 years: 200 to 300 mg";
        let lines = dose_lines(ibu, 200).unwrap();
        assert!(lines.contains("adults: 200 to 400 mg") && !lines.contains("every 6 to 8"), "{lines}");
        assert_eq!(dose_lines("# Title\nNo numbers here at all.", 300), None);
        assert!(dose_lines(&format!("{} 5 mg {}", "x ".repeat(300), "y ".repeat(300)), 200).unwrap().chars().count() <= 202);
    }
}
