"""Synthetic archives shared by Reading discovery and selection tests."""

import json
import shutil
from unittest.mock import Mock

from vntts.document_identity import sha256_file
from vntts.prepared_audio.store import PreparedAudioStore


def store_with_pack_copies(root, pack, *, games=("synthetic-game", "synthetic-game")):
    store = Mock(spec=PreparedAudioStore)
    store.root = root / "jobs"
    store.catalog = Mock()
    store.catalog.path = store.root / "preparation.sqlite3"
    store.directory_for.side_effect = lambda job_id: store.root / job_id
    store.generation_input_directories.return_value = ()
    story = pack.parent / "story-index.jsonl"
    name = json.loads(story.read_text().splitlines()[0])["game"]
    jobs = []
    copies = []
    for index, game in enumerate(games):
        job_id = f"job-{index}"
        directory = store.root / job_id / "game-packs" / ("pack-" + str(index) * 24)
        shutil.copytree(pack.parent, directory)
        copied_pack = directory / pack.name
        binding = json.loads(copied_pack.read_text())
        binding["game"]["id"] = game or name
        copied_pack.write_text(json.dumps(binding))
        copies.append(copied_pack)
        jobs.append(
            {
                "job_id": job_id,
                "game": name,
                "game_id": game,
                "catalog_story_index_sha256": sha256_file(story),
                "source_story_index": str(story),
                "story_index": str(story),
            }
        )
    store.catalog.playback_jobs.return_value = jobs
    return store, copies
