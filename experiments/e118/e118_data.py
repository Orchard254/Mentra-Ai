"""Human-authored E118 contextual contrasts. Two or three correct-length words
fit the visible spelling exactly. Data authored before model training.
"""
from __future__ import annotations
MASKS={
 '__ttle':('bottle','kettle'),
 'g__den':('garden','golden'),
 '__cket':('jacket','pocket'),
 'le__er':('leader','letter'),
 '_a_er':('paper','water'),
 'p__ple':('people','purple'),
 '_eason':('reason','season'),
 's__ence':('science','silence'),
 'se__ence':('sentence','sequence'),
 'w_n_er':('winner','wonder'),
 'wo__er':('wonder','worker'),
 'w___er':('winner','wonder','worker'),
}
# Each row: 6 training sentences, 2 development, 2 withheld paraphrase,
# and 2 withheld cue-transfer sentences (newer semantic cues / relations).
# The answer word never appears unmasked in its own input.
LESSONS={
'bottle':{
 'train':['She filled the __ttle with drinking water.','A cork sealed the glass __ttle.','He took a sip from the plastic __ttle.','The baby drank milk from a __ttle.','The bartender opened a cold __ttle of juice.','The reusable __ttle held a liter of water.'],
 'dev':['A narrow-necked __ttle was placed in the fridge.','He poured the juice out of the __ttle.'],
 'paraphrase':['The water __ttle was empty after the hike.','She removed the cap from the __ttle to take a drink.'],
 'novel':['They recycled the green glass __ttle after the picnic.','The shipwreck contained a message in a sealed __ttle.']},
'kettle':{
 'train':['The __ttle boiled water for tea.','Steam rose from the electric __ttle.','He placed the __ttle on the stove.','The whistling __ttle signaled hot water.','She switched on the __ttle before breakfast.','The tea-making __ttle had a metal handle.'],
 'dev':['The __ttle heated water for coffee.','A boiling __ttle sat beside the cups.'],
 'paraphrase':['He heard the stove-top __ttle whistle.','Water steamed from the __ttle as she prepared tea.'],
 'novel':['The induction hob quickly heated the stainless-steel __ttle.','For instant noodles, she first heated the __ttle.']},
'garden':{
 'train':['They planted tomatoes in the g__den.','The gardener watered the flowers in the g__den.','A fence surrounded the vegetable g__den.','She pulled weeds from her g__den.','The backyard g__den grew fresh herbs.','Bees visited flowers in the g__den.'],
 'dev':['The farmer planted seedlings in a g__den.','The soil in the g__den needed compost.'],
 'paraphrase':['Roses bloomed throughout her g__den.','She dug the earth in the g__den before planting.'],
 'novel':['A scarecrow stood among the carrot beds in the g__den.','The horticulturist tended the g__den during spring.']},
'golden':{
 'train':['The necklace was made from g__den metal.','Sunlight gave the sky a g__den glow.','The trophy had a bright g__den shine.','She wore a g__den ring on her finger.','At sunset the clouds looked g__den.','The medal was painted g__den.'],
 'dev':['A g__den crown sparkled under the lights.','The wheat fields shone g__den in the evening.'],
 'paraphrase':['The g__den coin reflected the sunlight.','He admired the g__den color of the setting sun.'],
 'novel':['An amber hue made the horizon appear g__den.','The gilded frame had a distinctly g__den finish.']},
'jacket':{
 'train':['He wore a warm __cket in winter.','The __cket had long sleeves and a zipper.','She put on her rain __cket.','The leather __cket kept him warm.','He hung his __cket in the closet.','The tailor sewed buttons on the __cket.'],
 'dev':['A thick __cket protected her from the cold.','She zipped her __cket before going outside.'],
 'paraphrase':['His blue __cket had torn sleeves.','She slipped into a wool __cket before leaving.'],
 'novel':['The motorcyclist wore a padded protective __cket.','A trench-style __cket covered his shoulders.']},
'pocket':{
 'train':['He put his keys into his __cket.','She carried coins in her trouser __cket.','The phone slipped out of his __cket.','His shirt had a small chest __cket.','He reached inside his __cket for money.','The child hid a marble in her __cket.'],
 'dev':['A folded note lay in his back __cket.','She pulled her wallet from her __cket.'],
 'paraphrase':['He tucked the receipt into a __cket.','She found loose change at the bottom of her __cket.'],
 'novel':['The backpack had a concealed side __cket for passports.','A tailor stitched an extra __cket into the trousers.']},
'leader':{
 'train':['The team elected a new le__er.','The le__er guided the group toward the goal.','Their political le__er addressed the crowd.','The captain was the le__er of the team.','She became the le__er of the organization.','The le__er made important decisions for everyone.'],
 'dev':['The expedition le__er set the route.','The crowd followed its respected le__er.'],
 'paraphrase':['The new le__er organized the volunteers.','Their le__er gave instructions to the team.'],
 'novel':['The elected le__er presided over the committee meeting.','The union chose a le__er to negotiate on its behalf.']},
'letter':{
 'train':['She wrote a le__er to her friend.','He put the le__er into an envelope.','The postman delivered a handwritten le__er.','The alphabet has a le__er called A.','A personal le__er arrived in the mail.','She signed the le__er before sending it.'],
 'dev':['The teacher asked pupils to write a le__er.','He opened the mailed le__er at home.'],
 'paraphrase':['She sealed the le__er and bought a stamp.','The le__er contained a message written in ink.'],
 'novel':['The pen-pal received a le__er from overseas.','The calligrapher decorated the first le__er of the name.']},
'paper':{
 'train':['She wrote notes on a sheet of _a_er.','He folded the _a_er into a plane.','The printer ran out of _a_er.','She drew a picture on white _a_er.','The textbook pages were made of _a_er.','He tore a small piece of _a_er.'],
 'dev':['A pencil left a mark on the _a_er.','The artist used thick drawing _a_er.'],
 'paraphrase':['She cut the _a_er with scissors.','The printer fed one sheet of _a_er at a time.'],
 'novel':['The origami artist creased the _a_er precisely.','The document was printed on recycled _a_er.']},
'water':{
 'train':['She drank a glass of _a_er.','Rain filled the lake with _a_er.','He poured _a_er into the cup.','The thirsty dog lapped up _a_er.','The river carried clear _a_er.','Plants need sunlight and _a_er to grow.'],
 'dev':['The _a_er flowed from the tap.','Ice melts into liquid _a_er.'],
 'paraphrase':['A cup of cold _a_er refreshed the runner.','The reservoir supplied fresh _a_er to the town.'],
 'novel':['The diver swam through the salty _a_er.','The irrigation canal delivered _a_er to the crops.']},
'people':{
 'train':['Many p__ple gathered in the town square.','The bus was full of p__ple.','Several p__ple waited in the queue.','The concert attracted thousands of p__ple.','The p__ple voted for a new mayor.','A group of p__ple entered the hall.'],
 'dev':['The p__ple cheered as the parade passed.','A large crowd of p__ple visited the market.'],
 'paraphrase':['Hundreds of p__ple attended the meeting.','The stadium was crowded with p__ple.'],
 'novel':['The census counted how many p__ple lived in the county.','A diverse community of p__ple shared the public space.']},
'purple':{
 'train':['The flower had deep p__ple petals.','She painted the wall p__ple.','The grapes were dark p__ple.','He wore a p__ple shirt.','The sky turned p__ple at dusk.','Red mixed with blue makes p__ple.'],
 'dev':['She chose p__ple paint for the room.','A p__ple ribbon decorated her hair.'],
 'paraphrase':['The p__ple dress matched the violet flowers.','The artist blended red and blue into p__ple.'],
 'novel':['The lavender fabric had a pale p__ple tint.','An amethyst gemstone appeared p__ple under the lamp.']},
'reason':{
 'train':['Explain the _eason for your decision.','There must be a good _eason for the delay.','She gave a logical _eason for leaving.','The judge asked for a _eason behind the choice.','He explained the _eason he was late.','The scientist searched for the _eason the machine failed.'],
 'dev':['Can you give the _eason for that action?','His argument lacked a clear _eason.'],
 'paraphrase':['The _eason for the accident was still unknown.','She could not explain the _eason for the change.'],
 'novel':['The investigator sought the underlying _eason for the discrepancy.','The committee demanded a valid _eason for the cancellation.']},
'season':{
 'train':['Winter is the coldest _eason of the year.','The rainy _eason starts soon.','Spring is a _eason when flowers bloom.','The football _eason ended in May.','Farmers plant crops during the wet _eason.','Summer is a hot _eason.'],
 'dev':['The dry _eason brought little rain.','The new football _eason begins in August.'],
 'paraphrase':['Autumn is the _eason when leaves fall.','The _eason shifted from dry to rainy.'],
 'novel':['The monsoon _eason flooded the fields.','The league announced the dates of its next sporting _eason.']},
'science':{
 'train':['She studied s__ence in the laboratory.','Experiments are important in s__ence.','The s__ence teacher explained atoms.','He enjoys learning physics and s__ence.','Researchers use evidence in s__ence.','The university has a s__ence department.'],
 'dev':['The textbook discussed s__ence and discovery.','The student conducted a s__ence experiment.'],
 'paraphrase':['The s__ence lesson involved chemistry.','She used experiments to test her s__ence hypothesis.'],
 'novel':['Peer review is an essential part of s__ence.','Scientific journals publish new findings in s__ence.']},
'silence':{
 'train':['The library was filled with s__ence.','Everyone sat in complete s__ence.','There was no sound, only s__ence.','The teacher requested s__ence during the exam.','The forest fell into deep s__ence.','They observed a minute of s__ence.'],
 'dev':['A sudden s__ence followed the loud noise.','She waited in absolute s__ence.'],
 'paraphrase':['The room became quiet and full of s__ence.','A moment of respectful s__ence followed the announcement.'],
 'novel':['After the engine stopped, an eerie s__ence settled over the valley.','The conductor held his hand up, demanding s__ence.']},
'sentence':{
 'train':['A se__ence begins with a capital letter.','The student wrote a complete se__ence.','The teacher asked for one se__ence of English.','Every se__ence ends with punctuation.','She corrected the grammar in the se__ence.','He read the first se__ence aloud.'],
 'dev':['The paragraph contained five se__ence examples.','The writer edited a long se__ence.'],
 'paraphrase':['She put a full stop at the end of the se__ence.','The English exercise required a single se__ence.'],
 'novel':['The editor removed a subordinate clause from the se__ence.','A question mark terminated the interrogative se__ence.']},
'sequence':{
 'train':['Arrange the numbers in the correct se__ence.','The next item in the se__ence is six.','She sorted the events into a se__ence.','A numeric se__ence can follow a pattern.','The steps must occur in the correct se__ence.','He memorized the se__ence of letters.'],
 'dev':['The digits formed an ascending se__ence.','The machine followed a fixed se__ence of commands.'],
 'paraphrase':['The teacher asked what number came next in the se__ence.','Put the actions in their proper se__ence.'],
 'novel':['The DNA se__ence was analyzed by the biologist.','The algorithm processed each operation in a predetermined se__ence.']},
'winner':{
 'train':['The w_n_er received the first-place trophy.','She was declared the w_n_er of the race.','The w_n_er celebrated the victory.','The judges announced the w_n_er.','The contest w_n_er collected a prize.','The final score showed who was the w_n_er.'],
 'dev':['The w_n_er stood on the podium.','He was the lucky w_n_er of the competition.'],
 'paraphrase':['The w_n_er raised the championship cup.','After the match the referee named the w_n_er.'],
 'novel':['The election w_n_er delivered a victory speech.','The jury selected a w_n_er from the finalists.']},
'wonder':{
 'train':['I w_n_er what happens next.','The child stared in w_n_er at the stars.','She began to w_n_er about the mystery.','The scientist felt w_n_er at the universe.','He could only w_n_er why it happened.','The crowd watched in silent w_n_er.'],
 'dev':['I often w_n_er where the birds go.','Her eyes opened wide with w_n_er.'],
 'paraphrase':['He gazed with w_n_er at the night sky.','She could not help but w_n_er about the outcome.'],
 'novel':['The astronomer expressed w_n_er at the distant galaxy.','The baffling result made her w_n_er whether the theory was right.']},
'worker':{
 'train':['The wo__er repaired the broken machine.','A factory wo__er operated the equipment.','The office wo__er finished the task.','The construction wo__er wore a helmet.','The wo__er earned a weekly salary.','A farm wo__er harvested the crops.'],
 'dev':['The warehouse wo__er lifted the boxes.','The wo__er arrived early for the shift.'],
 'paraphrase':['The wo__er signed the employment contract.','The skilled wo__er repaired the electrical wiring.'],
 'novel':['The union represented every wo__er at the factory.','The migrant wo__er received protective equipment.']}
}
# Some words participate in multiple patterns; convert their natural sentence
# prompts by swapping the correct masked marker for each competing pattern.
PRIMARY_MASK={w:m for m,ws in MASKS.items() for w in ws if w not in ('wonder','winner','worker')}
PRIMARY_MASK.update({'winner':'w_n_er','wonder':'w_n_er','worker':'wo__er'})

def make_rows(split):
    rows=[]
    for mask,words in MASKS.items():
        for word in words:
            base=PRIMARY_MASK[word]
            for i,template in enumerate(LESSONS[word][split]):
                # Same context with a different ambiguous visual pattern.
                text=template.replace(base,mask)
                assert text!=template or mask==base
                assert text.count(mask)==1,(mask,word,template)
                assert word not in text.lower().split(),(mask,word,text)
                rows.append({'pattern':mask,'context':text,'answer':word,'split':split,'template_index':i})
    assert len(set((r['pattern'],r['context']) for r in rows))==len(rows)
    return rows

def sanity():
    assert len(LESSONS)==21
    for mask,words in MASKS.items():
        assert len(words)>=2
        assert all(len(word)==len(mask) and all(c=='_' or c==v for c,v in zip(mask,word)) for word in words)
    for w,parts in LESSONS.items():
        for k,n in [('train',6),('dev',2),('paraphrase',2),('novel',2)]:
            assert len(parts[k])==n,(w,k)
    allrows=[r for split in ('train','dev','paraphrase','novel') for r in make_rows(split)]
    assert len(set((r['pattern'],r['context'].lower()) for r in allrows))==len(allrows)
    return {split:len(make_rows(split)) for split in ('train','dev','paraphrase','novel')}

if __name__=='__main__':print(sanity())