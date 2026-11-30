---
name: ste100
description: Rewrite any text in ASD-STE100 Simplified Technical English (STE). Use when the user asks for "STE", "ASD-STE100", "Simplified Technical English", "STE-100", or to rewrite, convert, or check a message, PR comment, doc, or procedure "in STE". Works on pasted text, a file, or a GitHub comment the user names. Keeps the meaning, technical names, code, numbers, and links unchanged.
---

# Rewrite text in ASD-STE100 Simplified Technical English

ASD-STE100 is a controlled language for technical text. It uses a restricted
vocabulary and short, simple sentences so that readers, including non-native
speakers, understand one meaning only. The official specification and dictionary
(ASD-STE100, Issue 9) are the authority. This skill applies its main writing rules;
it does not replace a full check against the official dictionary. Say so if the user
needs certified compliance.

## Steps

1. **Get the source text.** Use the text the user pasted, the file they named, or the
   GitHub comment or PR body they named (read it with `gh api`). Do not rewrite text
   you have not read in full.
2. **Find the parts.** Mark each part as *procedural* (instructions: what the reader
   must do) or *descriptive* (facts, explanations, results). Keep code blocks, inline
   code, commands, file paths, URLs, numbers, units, IDs, and quoted text unchanged.
3. **Rewrite** with the rules below. Keep the meaning, the facts, and the document
   structure (headings, lists, tables, links). Do not add or remove information.
4. **Check** the result with the script, then fix what it flags:
   ```bash
   python3 .claude/skills/ste100/scripts/ste_check.py <file>     # or: ... - < text
   ```
   The script is a heuristic. Treat a flag as a prompt to look, not as an error, and
   leave a flag in place only when the rule allows it (for example a technical name
   that ends in "-ing").
5. **Deliver** the rewritten text (see Output). If the user asked you to update a
   file or a GitHub comment, change it in place and say what you changed. Editing a
   GitHub comment or PR text is a visible change; do it only when the user asked.

## Rules

### Words

- **One word, one meaning.** Use a word only with its approved meaning. Use the same
  word for the same thing every time. Do not use synonyms for variety.
- **Simple words.** Replace complex or Latin words with the simple word (table below).
- **Technical names and technical verbs** are permitted: product names, field names,
  model names, units, commands, and words of the domain (for example `vLLM`,
  `InferenceRequest`, "encode", "merge", "deploy"). Keep them exactly as written.
- **Verbs:** use only these forms:
  - imperative ("Merge the branch.")
  - simple present ("The script checks the bytes.")
  - simple past ("The test failed.")
  - simple future ("C will send the result.")
  - infinitive ("Use the script to check the text.")
  - past participle only as an adjective ("the merged branch").
  Do not use "-ing" forms (progressive tenses, gerunds) unless they are part of a
  technical name. "We are reviewing" → "We review". "After merging" → "After you merge".
- **No phrasal verbs** when a simple verb exists: "set up" → "install" or "prepare";
  "find out" → "find"; "carry out" → "do"; "look into" → "examine".
- **Noun clusters:** no more than three words. Break longer clusters with
  prepositions: "edge frame selection budget value" → "the budget value for frame
  selection at the edge".
- **Articles:** do not omit "the", "a", "an", or "this" to make text shorter.
- **No contractions, idioms, or slang.** "can't" → "cannot"; "on the same page" →
  "agree".

### Sentences

- **Length:** procedural sentences have a maximum of 20 words. Descriptive sentences
  have a maximum of 25 words. Code, IDs, and numbers count as one word each.
- **One instruction per sentence**, unless the reader must do the actions at the same
  time.
- **Imperative for instructions.** "You should merge PR #2" → "Merge PR #2."
- **Condition first.** "Do X if Y" → "If Y, do X."
- **Active voice** in procedures. In descriptive text, use the active voice where
  possible; use the passive only when the agent is unknown or not important.
- **One topic per paragraph**, with a maximum of six sentences. Start with the main
  point.
- **Vertical lists** for parallel items and for steps. Number the steps in the order
  the reader does them.
- **Connect sentences** with simple words that show the logic: "thus", "but", "then",
  "because", "after", "before", "if", "when".
- **Warnings and cautions** start with a simple command, then give the risk:
  "Do not merge PR #4 now. It conflicts with four files."
- **Punctuation:** use simple punctuation. Avoid semicolons; make two sentences.

## Common replacements

These are frequent substitutions. The official STE dictionary is the authority for
any word not listed here.

| Do not use | Use |
|---|---|
| utilize, utilise, leverage, employ | use |
| ensure, verify that | make sure |
| perform, carry out, conduct | do |
| commence, initiate | start |
| terminate, cease, halt | stop |
| require, need (as verb) | is necessary, must |
| prior to | before |
| subsequent to, following | after |
| due to, owing to | because of |
| in order to | to |
| in the event that, in case | if |
| approximately, roughly, about (number) | approximately |
| numerous, a lot of | many |
| obtain, acquire | get |
| provide, supply | give |
| assist, facilitate | help |
| demonstrate, indicate | show |
| additional | more |
| modify, alter | change |
| determine | find |
| attempt | try |
| locate | find |
| remain | stay |
| however | but |
| therefore, hence, consequently | thus |
| in addition, moreover, furthermore | also |
| it is recommended that you | (imperative: "Do X.") |
| there is / there are … that | (rewrite with the real subject) |

## Output

Give the user:

1. **The rewritten text**, ready to paste, in the same format as the source
   (Markdown stays Markdown).
2. **A short list of the main changes** (three to five items), for example sentences
   split, passive changed to active, words replaced. Omit this list if the user asks
   for the text only.
3. **Open points**, only if the source was ambiguous: say which sentence and what the
   two possible meanings are. Do not guess a meaning.

## Example

Source:

> We're currently in the process of reviewing PRs #1–#3, and it is recommended that
> the C team ensures the adapter is returning yes_probability prior to the next run.

STE:

> We review PRs #1, #2 and #3 at this time.
>
> Before the next run, the C team must make sure that the adapter sends back
> `yes_probability`.
