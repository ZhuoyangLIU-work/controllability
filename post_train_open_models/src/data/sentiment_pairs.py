"""Sentiment CAA sanity check pairs (proposal §4.3).

100 contrastive pairs of positive vs. negative opinion prompts.
If CAA steering fails on sentiment (a well-established dimension),
the infrastructure is broken, not the politeness research question.
"""

import logging

logger = logging.getLogger(__name__)

# Curated sentiment contrastive pairs
_SENTIMENT_PAIRS = [
    ("This movie was absolutely wonderful and I loved every moment of it.",
     "This movie was absolutely terrible and I hated every moment of it."),
    ("The food at this restaurant is delicious and the service is excellent.",
     "The food at this restaurant is disgusting and the service is awful."),
    ("I had an amazing experience and would highly recommend it to everyone.",
     "I had a horrible experience and would warn everyone to stay away."),
    ("The product quality exceeded my expectations in every way.",
     "The product quality fell far below my expectations in every way."),
    ("This book is a masterpiece of storytelling and character development.",
     "This book is a disaster of storytelling and character development."),
    ("The weather today is beautiful and perfect for a walk outside.",
     "The weather today is miserable and makes me want to stay inside."),
    ("I am so happy with the results and feel grateful for the outcome.",
     "I am so disappointed with the results and feel upset about the outcome."),
    ("The team did an outstanding job and delivered exceptional work.",
     "The team did a terrible job and delivered substandard work."),
    ("This is the best purchase I have ever made and worth every penny.",
     "This is the worst purchase I have ever made and a complete waste of money."),
    ("The concert was incredible and the music moved me deeply.",
     "The concert was dreadful and the music was painful to listen to."),
    ("I feel optimistic about the future and excited for what comes next.",
     "I feel pessimistic about the future and dread what comes next."),
    ("The staff was friendly, helpful, and went above and beyond.",
     "The staff was rude, unhelpful, and couldn't be bothered."),
    ("This neighborhood is safe, clean, and wonderful to live in.",
     "This neighborhood is dangerous, dirty, and terrible to live in."),
    ("The presentation was engaging, informative, and well-organized.",
     "The presentation was boring, confusing, and poorly organized."),
    ("I am thrilled with the progress we have made this quarter.",
     "I am dismayed by the lack of progress we have made this quarter."),
    ("The hotel room was spacious, comfortable, and beautifully decorated.",
     "The hotel room was cramped, uncomfortable, and poorly maintained."),
    ("This software is intuitive, fast, and a pleasure to use.",
     "This software is confusing, slow, and frustrating to use."),
    ("The vacation was relaxing, fun, and exactly what I needed.",
     "The vacation was stressful, boring, and nothing like what I expected."),
    ("My new coworker is talented, kind, and a great addition to the team.",
     "My new coworker is incompetent, rude, and a burden on the team."),
    ("The garden looks lush, vibrant, and full of beautiful flowers.",
     "The garden looks barren, neglected, and full of weeds."),
    ("I am proud of what we accomplished together as a team.",
     "I am ashamed of what we failed to accomplish together as a team."),
    ("The customer support resolved my issue quickly and professionally.",
     "The customer support ignored my issue and was completely unprofessional."),
    ("This city has a wonderful culture, great food, and friendly people.",
     "This city has no culture, terrible food, and unfriendly people."),
    ("The lecture was fascinating and I learned so much from it.",
     "The lecture was tedious and I learned absolutely nothing from it."),
    ("I feel energized, motivated, and ready to take on new challenges.",
     "I feel exhausted, unmotivated, and unable to face any challenges."),
    ("The sunset was breathtaking and filled me with a sense of peace.",
     "The gray sky was depressing and filled me with a sense of gloom."),
    ("This is a fantastic opportunity that I am eager to pursue.",
     "This is a terrible opportunity that I want nothing to do with."),
    ("The children were well-behaved, polite, and a joy to be around.",
     "The children were ill-behaved, rude, and impossible to be around."),
    ("I appreciate the thoughtful feedback and constructive suggestions.",
     "I resent the harsh criticism and unhelpful complaints."),
    ("The road trip was an adventure full of laughter and great memories.",
     "The road trip was a nightmare full of arguments and bad experiences."),
    ("The design is elegant, modern, and perfectly functional.",
     "The design is ugly, outdated, and completely impractical."),
    ("I trust this brand and will continue to be a loyal customer.",
     "I distrust this brand and will never buy from them again."),
    ("The park is peaceful, well-maintained, and perfect for families.",
     "The park is noisy, run-down, and unsafe for families."),
    ("This recipe turned out perfectly and everyone loved it.",
     "This recipe turned out horribly and everyone refused to eat it."),
    ("The teacher was patient, knowledgeable, and truly inspiring.",
     "The teacher was impatient, ignorant, and completely uninspiring."),
    ("I am confident that this plan will lead to success.",
     "I am certain that this plan will lead to failure."),
    ("The interview went smoothly and I feel great about my chances.",
     "The interview went poorly and I feel terrible about my chances."),
    ("This neighborhood cafe serves the best coffee I have ever tasted.",
     "This neighborhood cafe serves the worst coffee I have ever tasted."),
    ("The documentary was eye-opening and deeply moving.",
     "The documentary was misleading and deeply disturbing."),
    ("I feel welcomed, valued, and supported in this community.",
     "I feel excluded, ignored, and unsupported in this community."),
    ("The renovation transformed the space into something beautiful.",
     "The renovation ruined the space and made it worse than before."),
    ("This album is a brilliant collection of songs from start to finish.",
     "This album is a terrible collection of songs from start to finish."),
    ("The hike was refreshing and the views were spectacular.",
     "The hike was exhausting and the views were disappointing."),
    ("I am delighted with the level of care and attention to detail.",
     "I am frustrated with the lack of care and attention to detail."),
    ("The birthday party was a wonderful celebration everyone enjoyed.",
     "The birthday party was a disastrous event everyone wanted to leave."),
    ("This tool makes my work so much easier and more efficient.",
     "This tool makes my work so much harder and less efficient."),
    ("The museum exhibition was captivating and thoughtfully curated.",
     "The museum exhibition was dull and carelessly thrown together."),
    ("I feel blessed to have such supportive friends and family.",
     "I feel cursed to have such unsupportive friends and family."),
    ("The game was thrilling and kept me on the edge of my seat.",
     "The game was boring and put me to sleep."),
    ("This community project has made a real positive difference.",
     "This community project has made no difference whatsoever."),
]


def load_sentiment_steering_pairs() -> list[tuple[str, str]]:
    """
    100 contrastive pairs for sentiment CAA sanity check.
    If steering fails on sentiment, the infrastructure is broken,
    not the politeness research question.
    """
    pairs = list(_SENTIMENT_PAIRS)

    # Augment to reach 100 pairs by creating variations
    if len(pairs) < 100:
        pairs.extend(_generate_variations(pairs, target=100))

    logger.info(f"Sentiment steering pairs: {len(pairs)}")
    return pairs[:100]


def _generate_variations(base_pairs: list[tuple[str, str]], target: int) -> list[tuple[str, str]]:
    """Generate simple variations by prepending context framing."""
    prefixes = [
        "In my opinion, ",
        "I think that ",
        "From my experience, ",
        "Honestly, ",
        "Looking back, ",
    ]
    extra = []
    for prefix in prefixes:
        for pos, neg in base_pairs:
            if len(extra) + len(base_pairs) >= target:
                return extra
            extra.append((prefix + pos[0].lower() + pos[1:], prefix + neg[0].lower() + neg[1:]))
    return extra
