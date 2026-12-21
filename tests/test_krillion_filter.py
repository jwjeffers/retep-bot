import asyncio
from core import database
from core.markov import MarkovChain


def _run(coro):
    return asyncio.run(coro)


def test_is_krillion_message_matches_share_formats():
    sample_1 = "Krillion #159 🦐\n445\n\n🏮🦑🦑🦑🦑🦑🦑"
    sample_2 = "Krillion #156 🦐\n300\n\n🦑🦑🦑🦑🦑⬛⬛"
    sample_3 = "krillion #42\n120\n🦑🦑"
    sample_4 = "Krillion #159 🦐\n445\n\n🏮🦑🦑🦑🦑🦑🦑."
    sample_5 = "look at this score\nKrillion #159 🦐\n445\n\n🏮🦑🦑🦑🦑🦑🦑"

    assert database.is_krillion_message(sample_1)
    assert database.is_krillion_message(sample_2)
    assert database.is_krillion_message(sample_3)
    assert database.is_krillion_message(sample_4)
    assert database.is_krillion_message(sample_5)


def test_is_krillion_message_ignores_normal_chat():
    assert not database.is_krillion_message("")
    assert not database.is_krillion_message("Krillion #159 was brutal today")
    assert not database.is_krillion_message("anyone playing krillion today?")
    assert not database.is_krillion_message("🦐 🐟")
    assert not database.is_krillion_message("Yea fuckin mogo smh")


def test_purge_krillion_messages_cleans_db(tmp_path):
    db_path = str(tmp_path / "test.db")
    _run(database.init_db(db_path))

    _run(database.store_messages([
        {
            "id": 1,
            "channel_id": 10,
            "guild_id": 1,
            "author_name": "KrillSirk",
            "author_id": 100,
            "content": "Krillion #159 🦐\n445\n\n🏮🦑🦑🦑🦑🦑🦑",
            "timestamp": "2026-12-20T07:06:00+00:00",
        },
        {
            "id": 2,
            "channel_id": 10,
            "guild_id": 1,
            "author_name": "KrillSirk",
            "author_id": 100,
            "content": "Krillion #156 🦐\n300\n\n🦑🦑🦑🦑🦑⬛⬛",
            "timestamp": "2026-12-17T07:06:00+00:00",
        },
        {
            "id": 3,
            "channel_id": 10,
            "guild_id": 1,
            "author_name": "KrillSirk",
            "author_id": 100,
            "content": "Krillion #159 was tough today",
            "timestamp": "2026-12-20T07:07:00+00:00",
        },
    ]))
    _run(database.boost_message(1, "Krillion #159 🦐\n445\n\n🏮🦑🦑🦑🦑🦑🦑"))
    _run(database.boost_message(1, "Yea fuckin mogo smh"))

    result = _run(database.purge_krillion_messages())
    assert result == {"messages": 2, "boosted": 1}
    assert _run(database.get_message_count(1)) == 1
    assert _run(database.get_boosted_messages(1)) == [("Yea fuckin mogo smh", 1)]


def test_markov_skips_krillion_messages():
    chain = MarkovChain(order=3)
    chain._build_chain([
        {"content": "Krillion #159 🦐\n445\n\n🏮🦑🦑🦑🦑🦑🦑", "author_name": "KrillSirk"},
        {"content": "We playing league of legends tonight boys", "author_name": "Hog"},
    ])
    assert chain.message_count == 1
