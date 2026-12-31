"""Exhaust every age × subject × topic × level, with no external services."""
from unittest import TestCase
from verifyd_learning import activities, learning_catalog, game_rounds, POINTS, GAMES, _DATA


class CatalogCoverage(TestCase):
    def test_minimums_and_validity(self):
        self.assertEqual(list(POINTS.values()), [1,2,3,5])
        self.assertGreaterEqual(len(GAMES), 4)
        for area in ('classroom','therapy'):
            config = learning_catalog(area)
            for subject, topics in config['subjects'].items():
                self.assertGreaterEqual(len(topics), 3)
                for topic in topics:
                    pairs = _DATA[area][subject][topic]
                    for part in (0,1):
                        self.assertEqual(len({v[part].strip().casefold() for v in pairs}), 6)
                        self.assertTrue(all(v[part].strip() for v in pairs))
                    for age in config['age_bands'] + config['game_bands']:
                        previous = [0]*4
                        for difficulty, points in POINTS.items():
                            args = dict(area=area,subject=subject,topic=topic,age_band=age,difficulty=difficulty)
                            items = activities(**args)['activities']
                            self.assertGreaterEqual(len({x['title'] for x in items}),4)
                            self.assertEqual(len({x['instructions'] for x in items}),len(items))
                            for i,item in enumerate(items):
                                self.assertEqual(item['rank_points'],points)
                                self.assertLessEqual(len(item['title']),160)
                                body = item['instructions']
                                self.assertTrue(body.startswith(f'Field guide · {subject} · {topic}\n\n'))
                                self.assertLess(len(body), 11500)
                                count = body.count('Hint · ')
                                self.assertGreater(count, previous[i])
                                previous[i]=count
                            for game in GAMES:
                                batch=game_rounds(game=game,**args)
                                self.assertEqual(len(batch),4)
                                self.assertEqual(len({
                                    (q["prompt"].removeprefix("Bonus review · "), tuple(sorted(q["choices"])))
                                    for q in batch
                                }), 4)
                                for q in batch:
                                    self.assertTrue(q['prompt'])
                                    self.assertEqual(len(set(q['choices'])),3)
                                    self.assertIn(q['correct'],range(3))
                                    self.assertEqual(q['explanation'], 'Correct choice: '+q['choices'][q['correct']]+'.')

    def test_catalog_contract(self):
        for topic in ('Biology','Physics','Chemistry','Earth science','Astronomy','Ecology'):
            self.assertIn(topic,learning_catalog('classroom')['subjects']['Science'])
        for subject in ('Speech & Language','Occupational Therapy'):
            self.assertGreaterEqual(len(learning_catalog('therapy')['subjects'][subject]), 12)
        fixture = dict(area='classroom',subject='Science',topic='Biology',age_band='K-2',difficulty='Standard')
        for key in fixture:
            with self.assertRaises(ValueError):
                activities(**{**fixture,key:'invalid'})
        with self.assertRaises(ValueError):
            game_rounds(game='unknown',**fixture)
