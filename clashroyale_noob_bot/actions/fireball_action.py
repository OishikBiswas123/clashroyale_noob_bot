from clashroyale_noob_bot.actions.generic.spell_action import SpellAction
from clashroyale_noob_bot.game.cards import Cards


class FireballAction(SpellAction):
    CARD = Cards.FIREBALL
    RADIUS = 2.5
