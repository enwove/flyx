# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Write the flyx-authored expert-routing training set as UTF-8 JSONL on stdout."""

import json
import sys


QUESTIONS = {
    "chat": [
        "Help me tell a friend that the second-hand piano will fit in my room but the bench will not. Suggest two ways we could practice together.",
        "Write the opening minute of a radio interview with a retired ferry steward. Include a follow-up that picks up a detail in the guest's answer.",
        "Our library has a shelf of unclaimed mittens. Write a playful sign for children and a clear message for the adults who bring them.",
        "I am learning to hear the bass line in a song. Plan a ten-minute listening session for someone without an instrument.",
        "A community print shop has one press and several beginners. Write a friendly explanation of how to share drying space.",
    ],
    "code": [
        "Implement a Python function that rotates a rectangular palette of color indices clockwise. Use a two-by-three example and explain how an empty palette is handled.",
        "Design a small Rust enum for the states of a vending machine that dispenses postcards. Show a legal transition and how you would return a coin after a failed sale.",
        "In SQL, show how a theater could find seats with an empty neighbor in the same row. Include a gap in the seat numbering in the sample data.",
        "Write a JavaScript function that merges two sorted playlists by start time while preserving the order of ties. Show its behavior when both lists contain a song at time zero.",
        "A Go service measures the weight of delivered parcels. Sketch an interface for its scale and a fake implementation that returns a different reading on each call.",
    ],
    "multilingual": [
        "Escribe una conversación entre dos personas que montan una exposición de abanicos. Una se preocupa por las etiquetas y la otra por la iluminación.",
        "En français, écris une lettre au responsable d'un atelier de gravure pour demander comment conserver une première estampe.",
        "日本語で、字幕を初めて作る学生に向けて、長い台詞を二行に分ける工夫を例とともに説明してください。",
        "用中文写一份给新成员的说明，介绍合奏排练时怎样标记换气位置，以及两位演奏者意见不同时怎样试奏比较。",
        "Beschreibe für eine Jugendgruppe, wie sie eine Geräuschkarte vom Bahnhof zeichnet. Verwende Beispiele für nahe und ferne Geräusche.",
    ],
    "reasoning": [
        "A stage curtain consists of six panels alternating copper and grey. Two adjacent panels are removed for repair. Which color patterns can remain if the other panels stay in order? Explain duplicates.",
        "A bakery stamps each tray with one of three shapes and one of four letters. Two shapes cannot be paired with the last letter. How many distinguishable trays can be marked? Give a second counting argument.",
        "Four bookbinders start separate jobs. Their drying times are 7, 11, 13 and 17 minutes. Only one drying rack is available. Explain which job should go first to minimize the sum of completion times and why.",
        "A mobile has two equal arms. One side carries three equal glass beads, the other a brass ring and one bead. After removing one bead from each side, explain what changes about the torque balance.",
        "A staircase has eight risers. You may take one or three at once, but never two successive jumps of three. Build a counting recurrence and check it on the smaller staircases.",
    ],
}


def documents():
    # Original synthetic instrument logs. The repeated schema makes the values comparable across runs.
    for station, material, unit, instrument in [
        ("paper room", "paper strip", "millimeters", "folding gauge"),
        ("clay room", "clay tile", "grams", "bench balance"),
        ("string room", "linen cord", "centimeters", "measuring wheel"),
    ]:
        notes = []
        for run in range(1, 33):
            before = 60 + (run * 23 + len(material)) % 49
            after = before - (run * 7 + len(unit)) % 19
            shelf = ("red", "blue", "ochre")[run % 3]
            note = ("A trainee checked the mark twice.", "The supervisor replaced the label.",
                    "The sample rested overnight.", "A second operator confirmed the reading.")[run % 4]
            notes.append(f"Run {run}, {station}. The {material} from the {shelf} shelf measured "
                         f"{before} {unit} at intake and {after} {unit} after conditioning on the "
                         f"{instrument}. {note}")
        yield ("Use this workshop log to write a shift handover. List the runs with the largest "
               "decrease, compare the shelf groups, and distinguish the measurements from operator notes.\n\n"
               + "\n".join(notes))


def corpus():
    for domain, questions in [*QUESTIONS.items(), ("document", documents())]:
        for number, question in enumerate(questions, 1):
            yield {"id": f"{domain}-{number:02}", "question": question}


if __name__ == "__main__":
    for record in corpus():
        sys.stdout.buffer.write((json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8"))
