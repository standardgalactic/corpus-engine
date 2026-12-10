import hashlib
import unittest

from relationship_identity import relationship_key


class RelationshipIdentityTests(unittest.TestCase):

    def test_order_invariance(self):

        self.assertEqual(
            relationship_key("family-a", "family-b"),
            relationship_key("family-b", "family-a"),
        )

    def test_distinct_relationships(self):

        self.assertNotEqual(
            relationship_key("family-a", "family-b"),
            relationship_key("family-a", "family-c"),
        )

    def test_canonical_serialization(self):

        expected = hashlib.sha256(
            b"family-a\nfamily-b"
        ).hexdigest()

        self.assertEqual(
            relationship_key("family-a", "family-b"),
            expected,
        )

    def test_literal_escape_is_not_separator(self):

        incorrect = hashlib.sha256(
            b"family-a\\nfamily-b"
        ).hexdigest()

        self.assertNotEqual(
            relationship_key("family-a", "family-b"),
            incorrect,
        )


if __name__ == "__main__":
    unittest.main()
