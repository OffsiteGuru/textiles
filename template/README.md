# MODEL NAME

<!-- Template: copy this folder to programs/<author>/<program>/, fill it in, and
     add your program and tokenizer.json. See docs/program-guide.md. -->

One or two sentences: which model this is, what is different about this
program, and who it is for.

- **Weights:** link, commit, license, download size
- **Memory needed:**
- **Conversations at once and context for each:**
- **Tools, reasoning levels, images:**
- **Sampling options applied:**
- **Not supported:**

## Speed

Name the halogen version, the machine, the prompt and reply length, the number
of clients, and whether the run was greedy or sampled.

To show these speeds on Halogen Arena, also add `reported`, with the measured
`weights`, to `provenance.json`. See
[CONTRIBUTING](https://github.com/peonist-ai/textiles/blob/main/CONTRIBUTING.md#provenancejson).

| Clients | Prompt tokens | Prefill tok/s | Decode tok/s |
| ---: | ---: | ---: | ---: |

## What was tested

Which checks from the
[program guide](https://github.com/peonist-ai/textiles/blob/main/docs/program-guide.md#test-it-on-halogen)
passed, and on which halogen version.
