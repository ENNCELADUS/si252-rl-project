"""The text of a problem, as the models get it.

The dataset has text from PDF files. The corrections below repair what contradicts the
official tests, and remove the name of the contest. We compared the input format, the
limits and the examples of each selected problem with all its official tests.
"""

import re

# Text in the dataset, and the right text.
CORRECTIONS = {
    "BOI-2025-contest-dev": [
        ("2025.04.27\n\n", ""),
    ],
    "BOI-2025-contest-boi": [
        ("**BOI 2025, Day 1. Available memory: 256 MB.** *2025.04.26*\n\n", ""),
    ],
    "BOI-2025-contest-exp": [
        (
            "BOI 2025, Day 2. Available memory: 1024 MB.\n\n![](BOI)\n\n2025.04.27\n\n",
            "",
        ),
        ("2a + 2b,", "$2^a + 2^b$,"),
        (r"$2^{\\max(a,b)+1}$", r"$2^{\max(a,b)+1}$"),
        (
            r"a fragment of the $\ell$-th power of two and ending at",
            r"a fragment that starts at the $\ell$-th power of two and ends at",
        ),
        (
            "| For the input data: | the correct result is: |\n"
            "|---------------------|------------------------|\n"
            "| `8 4`                 | `7`                      |\n"
            "| `2 4 2 5 4 4 4 5`     |                        |\n"
            "| `4 8`                 | `7`                      |\n"
            "| `1 4`                 | `7`                      |\n"
            "| `2 5`                 | `8`                      |\n"
            "| `1 7`                 | `8`                      |",
            "Input:\n"
            "\n"
            "```\n"
            "8 4\n"
            "2 4 2 5 4 4 4 5\n"
            "4 8\n"
            "1 4\n"
            "2 5\n"
            "1 7\n"
            "```\n"
            "\n"
            "Output:\n"
            "\n"
            "```\n"
            "7\n"
            "7\n"
            "7\n"
            "8\n"
            "```",
        ),
    ],
    "JOI-2024-JOI-2024-ho-t5_Road_Service_2": [
        (
            "Here, Query<sub>k</sub>",
            "The rows of *A* and *B* have no spaces: each row is one string of "
            "0 and 1, such as `001`.\n"
            "\n"
            "Here, Query<sub>k</sub>",
        ),
    ],
    "IATI-2024-junior-aquarelle": [
        ("# XV INTERNATIONAL ADVANCED TOURNAMENT IN INFORMATICS SHUMEN 2024\n\n", ""),
    ],
    "IATI-2024-senior-lexgcd": [
        ("# XV INTERNATIONAL ADVANCED TOURNAMENT IN INFORMATICS\n", ""),
        (r"\(2 < K < N\)", r"\(2 \le K \le N\)"),
        (
            "|    5     |   4    |      1, 2, 4      |",
            "|    5     |   4    |       1 - 4       |",
        ),
        ("| 3 2 1   | 3 6 9    |", "| 3 2 1   | 3 6 9 21 |"),
        ("|         | 21         |", "|         |            |"),
    ],
    "NOINordic-2024-contest-thinice": [
        (
            "# NOI 2024 Thin Ice\n"
            "\n"
            "[TASK](https://cses.fi/495/task/C/) | "
            "[SUBMIT](https://cses.fi/495/submit/C/) | "
            "[RESULTS](https://cses.fi/495/view/C/)\n",
            "# Thin Ice\n",
        ),
        (
            "Start: 2024-03-06 15:00:00\n"
            "End: 2024-03-06 20:00:00\n"
            "Contest has ended\n"
            "\n"
            "## Tasks\n"
            "\n"
            "*   **A** [Anime Shops](https://cses.fi/495/task/A)\n"
            "*   **B** [Chair Game](https://cses.fi/495/task/B)\n"
            "*   **C** [Thin Ice](https://cses.fi/495/task/C)\n"
            "\n"
            "## Your submissions\n"
            "\n",
            "",
        ),
    ],
    "CCO-2024-Canadian_Computing_Olympiad-d1p3": [
        ("# 2024 Canadian Computing Olympiad\n# Day 1, Problem 3\n", ""),
    ],
    "COCI-2024-CONTEST_#4-lepeze": [
        (
            "|       |             | 2 1   |\n"
            "| Output | Output      | Output |\n"
            "| 0 1   | 1 1         | 4 12  |\n"
            "| 1 1   | 2 1         | 3 6   |\n"
            "|       | 1 1 | 1 2 5 1 4 |\n"
            "|       |             | 2 1   |",
            "|       |             | 2 1   |\n"
            "|       |             | 1 2 5 1 4 |\n"
            "|       |             | 2 1   |\n"
            "| Output | Output      | Output |\n"
            "| 0 1   | 1 1         | 4 12  |\n"
            "| 1 1   | 2 1         | 3 6   |\n"
            "|       | 1 1         |       |",
        ),
    ],
    "COCI-2024-CONTEST_#5-trokut": [
        (
            "### Croatian Open Competition in Informatics\n"
            "### Round 5, March 16th 2024\n"
            "\n",
            "",
        ),
    ],
    "JOI-2024-JOI_spring-2024-sp_Growing_Vegetables_is_Fun_5": [
        ("*Ai* ≤ 109 ", "*Ai* ≤ 10^9 "),
        ("*Bj* ≤ 109 ", "*Bj* ≤ 10^9 "),
        ("*Ck* ≤ 109 ", "*Ck* ≤ 10^9 "),
    ],
    "OOI-2024-final-Strong_Connectivity_Strikes_Back": [
        (
            "Solutions that correctly determine the maximum size of the set "
            "*A* but incorrectly present the number of such subsets will "
            "receive partial points.",
            "There are no partial points: both numbers must be right.",
        ),
        (
            " If you do not want to present the number of such subsets, then "
            "in the second line, instead, output any number from −1 to "
            "10<sup>9</sup> + 6. In this case, your solution will receive "
            "partial points for the test.",
            "",
        ),
        (
            "Otherwise, if the size of the maximum subset of edges whose "
            "directions can be erased is correctly calculated in all tests of "
            "the group, but the number is incorrect in at least one test of "
            "the group, partial points are awarded for the group. Note that "
            "dependent groups will be tested in this case and may even be "
            "scored full points.\n"
            "\n",
            "",
        ),
    ],
    "COCI-2025-CONTEST_#1-uciteljica": [
        ("($1 < K < 4$)", r"($1 \le K \le 4$)"),
        (
            "there must be at least 1 number that appears exactly once, at "
            "least 1 number that appears exactly twice, and at least 1 number "
            "that appears exactly $K$ times.",
            "for each $j$ from 1 to $K$, there must be at least 1 number that "
            "appears exactly $j$ times.",
        ),
    ],
}

IMAGE = r"!\[[^\]]*\](?:\([^)]*\)|\[\d+\])"  # the models get no pictures


def clean(problem_id: str, text: str) -> str:
    for old, new in CORRECTIONS.get(problem_id, ()):
        if text.count(old) != 1:
            raise ValueError(f"The statement of {problem_id} changed: {old!r}")
        text = text.replace(old, new)
    text = re.sub(rf"\[{IMAGE}\]\([^)]*\)|{IMAGE}|^\[\d+\]: .*$", "", text, flags=re.M)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if text.count("```") % 2:  # an open block would also contain the job
        text += "\n```"
    return text
