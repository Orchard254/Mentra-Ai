"""Human-authored fixed cloze lesson. Each item has exactly one [MASK].
Gold is an exact string from the 12-word closed bank, not free-form natural language.
The designated train/dev/test templates are distinct and fixed before model fit.
"""
LESSONS={
'blanket':{
 'train':[
 'Before sleeping, she pulled a [MASK] over her legs.',
 'A thick [MASK] kept the baby warm.',
 'He wrapped himself in a soft [MASK].',
 'Cold nights are easier with a warm [MASK].',
 'The bed had a pillow and a [MASK].',
 'She folded the wool [MASK] after waking.',
 'The child slept beneath a [MASK].',
 'He tucked a [MASK] around the sleeping dog.' ],
 'dev':['The sleeping child was covered with a [MASK].','She put a heavy [MASK] on the mattress.'],
 'test':['The camper needed extra bedding, so he brought a [MASK].', 'A woolen [MASK] lay at the foot of the cot.', 'He shivered and drew the [MASK] around his shoulders.', 'Every guest received a pillow, sheet, and [MASK].']},
'kettle':{
 'train':['She filled the [MASK] with water before boiling it.', 'The tea [MASK] whistled on the stove.', 'He lifted the hot [MASK] off the burner.', 'For tea, pour water into the [MASK].', 'The metal [MASK] began to whistle.', 'The [MASK] heated water for morning tea.', 'When water boiled, she switched off the [MASK].', 'She set the [MASK] on the stovetop.'],
 'dev':['A [MASK] sat next to the teapot.', 'He poured steaming water out of the [MASK].'],
 'test':['The electric [MASK] switched off when water boiled.', 'He plugged in the [MASK] to prepare coffee.', 'Steam rose from the [MASK] in the kitchen.', 'She bought an appliance for boiling water: a [MASK].']},
'crystal':{
 'train':['The quartz [MASK] sparkled under the lamp.', 'A clear [MASK] formed inside the cave.', 'She wore a necklace with a shining [MASK].', 'The miner uncovered a purple [MASK].', 'Light passed through the transparent [MASK].', 'A beautiful [MASK] grew in the rock.', 'The gem dealer polished a [MASK].', 'He examined the mineral [MASK] under a lens.'],
 'dev':['The [MASK] refracted the sunlight.', 'They found a natural [MASK] in the mine.'],
 'test':['The geologist studied a gemstone shaped like a [MASK].', 'A violet [MASK] glimmered in the display case.', 'The museum displayed a translucent quartz [MASK].', 'The mineral specimen contained one large [MASK].']},
'brother':{
 'train':['My parents other son is my [MASK].', 'He is the older [MASK] in our family.', 'I play football with my younger [MASK].', 'My sister and my [MASK] attend the same school.', 'She introduced her [MASK] to her friends.', 'My [MASK] and I share the same parents.', 'The boy called his [MASK] for help.', 'I have one sister and one [MASK].'],
 'dev':['Her twin [MASK] came to visit.', 'The two boys are siblings; one is the others [MASK].'],
 'test':['My mothers son, who is not me, is my [MASK].', 'His male sibling is his [MASK].', 'I invited my parents and my younger [MASK].', 'The family has one daughter and her little [MASK].']},
'feather':{
 'train':['The bird dropped a [MASK] from its wing.', 'A soft [MASK] floated through the air.', 'The ducks [MASK] was light and fluffy.', 'She found a [MASK] on the ground by the nest.', 'A white [MASK] came loose from the hen.', 'The parrot lost a colorful [MASK].', 'He used a [MASK] to decorate his hat.', 'The goose had a loose [MASK] on its wing.'],
 'dev':['A small [MASK] fell from the eagles wing.', 'A birds [MASK] drifted slowly down.'],
 'test':['The nest contained a long tail [MASK].', 'She found a light plume, a single [MASK].', 'One [MASK] fluttered from the peacocks tail.', 'The bird preened every [MASK] in its wings.']},
'bridge':{
 'train':['They crossed the river using the [MASK].', 'The steel [MASK] connected both banks.', 'We drove across the [MASK] above the water.', 'A wooden [MASK] went over the stream.', 'The [MASK] linked two sides of the valley.', 'Cars crossed the long [MASK] over the river.', 'The engineer inspected the suspension [MASK].', 'A narrow [MASK] let walkers cross the creek.'],
 'dev':['They built a [MASK] to span the gorge.', 'The village used the foot [MASK] over the river.'],
 'test':['A concrete structure carried the highway across the valley: the [MASK].', 'The pedestrians walked above the river on a [MASK].', 'An arch shaped [MASK] joined the two riverbanks.', 'We crossed the canal by means of a [MASK].']},
'capture':{
 'train':['The camera can [MASK] a clear image.', 'She tried to [MASK] the bird in a photograph.', 'The photographer wanted to [MASK] the moment.', 'A video recorder can [MASK] sound and movement.', 'The player tried to [MASK] the opponents flag.', 'The security team worked to [MASK] the fugitive.', 'The sensor will [MASK] every movement.', 'We need to [MASK] the details before they disappear.'],
 'dev':['A trap was set to [MASK] the escaped animal.', 'The camera failed to [MASK] the scene.'],
 'test':['The photographer pressed the shutter to [MASK] the sunset.', 'The software can [MASK] a screenshot.', 'The officers planned to [MASK] the suspect alive.', 'A microphone can [MASK] a voice for later playback.']},
'combine':{
 'train':['To make dough, [MASK] flour and water.', 'We should [MASK] the two separate lists.', 'The chef will [MASK] the ingredients in a bowl.', 'Please [MASK] both sets into one group.', 'We can [MASK] our efforts to finish early.', 'Use a spoon to [MASK] the mixture.', 'They decided to [MASK] their resources.', 'To make a new blend, [MASK] these colors.'],
 'dev':['Put the liquids together and [MASK] them.', 'They agreed to [MASK] the two departments.'],
 'test':['To create the recipe, [MASK] butter with sugar.', 'The software can [MASK] data from different files.', 'He tried to [MASK] several ideas into one solution.', 'The teams chose to [MASK] their budgets.']},
'calculate':{
 'train':['Use a calculator to [MASK] the total.', 'Add the numbers to [MASK] the sum.', 'The accountant must [MASK] the tax.', 'She used a formula to [MASK] the distance.', 'Please [MASK] the final price.', 'The student learned to [MASK] the area.', 'He needs to [MASK] the monthly expenses.', 'The computer can [MASK] the average.'],
 'dev':['The engineer will [MASK] the load using an equation.', 'We need to [MASK] the exact cost.'],
 'test':['Find the numerical answer: [MASK] the result.', 'Using arithmetic, [MASK] the interest owed.', 'From the measurements, [MASK] the volume.', 'The scientist wrote an equation to [MASK] the speed.']},
'escape':{
 'train':['They tried to [MASK] from the locked room.', 'The prisoner planned to [MASK] the cell.', 'The rabbit managed to [MASK] from its cage.', 'He looked for a way to [MASK] the burning building.', 'The thief tried to [MASK] before police arrived.', 'The climbers needed to [MASK] the avalanche.', 'She ran to [MASK] the approaching danger.', 'A hole let the mouse [MASK] the trap.'],
 'dev':['The fire exit helped them [MASK] the smoke.', 'The animal broke loose and attempted to [MASK].'],
 'test':['To avoid capture, the suspect tried to [MASK].', 'They searched for a route out so they could [MASK].', 'The deer jumped the fence to [MASK] confinement.', 'When the alarm sounded, the inmates tried to [MASK].']},
'monitor':{
 'train':['Doctors [MASK] the patients heart rate.', 'The server team will [MASK] network traffic.', 'The teacher must [MASK] students during the exam.', 'The sensor can [MASK] the temperature.', 'Engineers [MASK] the battery voltage.', 'Nurses [MASK] the oxygen level.', 'The app allows us to [MASK] energy use.', 'We need to [MASK] the system continuously.'],
 'dev':['The technician will [MASK] bandwidth in real time.', 'The security officer must [MASK] the cameras.'],
 'test':['Watch the readings over time: [MASK] the pressure.', 'Hospital staff use instruments to [MASK] vital signs.', 'The administrator checks a dashboard to [MASK] activity.', 'A device is used to [MASK] humidity throughout the day.']},
'compare':{
 'train':['Please [MASK] the two prices.', 'We should [MASK] both answers for differences.', 'To choose a phone, [MASK] their features.', 'Scientists [MASK] results from the two trials.', 'She will [MASK] the two lists.', 'We need to [MASK] this years sales with last years.', 'The judge will [MASK] the evidence.', 'He asked us to [MASK] the alternatives.'],
 'dev':['Put the figures side by side and [MASK] them.', 'To identify similarities, [MASK] these options.'],
 'test':['Find differences between these graphs: [MASK] them.', 'Before buying, [MASK] the quality of both products.', 'The researcher will [MASK] outcomes across groups.', 'Examine both versions and [MASK] their performance.']}
}

def items(part):
    return [(text,word) for word in sorted(LESSONS) for text in LESSONS[word][part]]

if __name__=='__main__':
    for k in ('train','dev','test'):
        x=items(k); assert len(x)=={'train':96,'dev':24,'test':48}[k]
        assert all(s.count('[MASK]')==1 and label not in s.lower() for s,label in x)
        print(k,len(x))