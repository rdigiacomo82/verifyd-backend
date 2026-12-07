import unittest
from circle_distress_push import apple_payload, notification
class CircleNoticeTests(unittest.TestCase):
    def test_only_initial_opted_in_distress_can_interrupt_silent_mode(self):
        for kind, reminder in [('circle_distress', False), ('circle_distress', True), ('circle_distress_clear', False)]:
            state, text = notification(kind, reminder)
            for allowed in [False, True]:
                aps = apple_payload(state, text, allowed)['aps']
                self.assertEqual(aps['interruption-level'] == 'critical', allowed and state == 'distress')
                self.assertNotIn('content-available', aps)
    def test_calls_and_routine_messages_are_excluded(self):
        for kind in ['call_incoming', 'message_created', 'circle_range_exit']:
            with self.assertRaises(ValueError):
                notification(kind, False)
