# Video script (target 4:30, hard limit 5:00)

Slides: `video/slides.pdf` (11 slides). **M** = Maanas, **A** = Advit.
Times are where each slide should start if you speak at a normal pace (about 150 words a minute).
The split is even: Maanas about 320 words, Advit about 330.

You don't have to read it word for word. Say it in your own words if that feels more natural,
but keep the numbers exactly as written, because they match the paper.

---

### Slide 1, Title (0:00) M then A

**M:** Hi, I'm Maanas Goel...

**A:** ...and I'm Advit Ranawade. Our ESE 5420 project asks how many training examples a classifier needs to catch forged banknotes.

---

### Slide 2, The problem (0:09) M

**M:** We used the UCI Banknote Authentication dataset: photos of genuine and forged notes, each boiled down to four numbers.

The catch is that it's almost too easy. Plain logistic regression already gets about half a percent error, and with 270 test notes, 0.3 versus 0.6 percent is literally one note. So comparing accuracy just compares noise.

Instead we asked: how many labelled notes does each method need to reach two percent error, and then one percent?

---

### Slide 3, Data and how we tested (0:40) M

**M:** After removing duplicates, we split once: 1,078 notes for development and 270 for a test set we touched only at the very end.

Our baseline is logistic regression, compared with k-nearest neighbours, plus random forests, boosting and a small neural network as extensions.

For the learning curves, we trained on random samples from 10 to 800 notes, 50 times per size, tuned each method with cross-validation inside the sample, and tested on everything else. All methods got the same samples, so we compare them pair by pair, with error bars.

---

### Slide 4, Main result (1:16) M

**M:** Here's the main result. With few notes, logistic regression, in blue, is clearly better: 2.5 percent error at 50 notes versus 4.2 for kNN, a gap of about five standard errors.

Around 100 notes they tie. After 150, kNN pulls ahead and keeps dropping, while logistic regression flattens out near 0.6 percent. So which one is better depends on how much data you have.

---

### Slide 5, Why logistic regression stalls (1:41) A

**A:** So why does logistic regression stall? Our professor suggested a test: add squared and interaction terms. If it keeps improving, the plateau is bias.

And it does. The dotted line is worse with little data, 29 percent error at 10 notes, because more parameters means more variance. But it never flattens, reaching 0.05 percent at 800. So the straight-line model is just too simple here. kNN is the opposite: almost no bias, high variance, and the variance shrinks as you add notes.

---

### Slide 6, Is kNN cheating? (2:14) A

**A:** The obvious worry is that kNN is cheating. The forged rows repeat a pattern about every eight rows, probably several photos of the same note. If a near-copy is in training, nearest-neighbour just looks up the answer.

So we redrew every curve keeping each eight-row run on one side of the split. On the left, dashed is grouped and solid is random, and they basically overlap: the crossover is still there.

On the right, notes in the same run turn out to be far apart, 0.79 units, versus 0.11 to forged notes from other runs. They aren't near-copies, so kNN isn't cheating.

---

### Slide 7, Later-course methods (2:55) A

**A:** For the later-course methods, random forests and boosting learned slowest. The surprise was a small neural network with eight hidden units: best at every size, with zero errors in all 50 samples at 800 notes.

---

### Slide 8, How many notes do you need? (3:09) A

**A:** In numbers: to reach one percent error, kNN needs about 150 notes and logistic regression about 345, and their bootstrap intervals don't overlap, so that's a real gap. kNN and the quadratic model overlap, so that's a tie. The neural network needs about 92.

---

### Slide 9, The test set (3:26) M

**M:** We used the test set exactly once. Every method made zero to three mistakes out of 270, and no difference from the baseline beats its error bar, so it's a tie. That's what we expected, and it's why the learning curves, not the test set, answer our question.

---

### Slide 10, Limitations (3:45) A

**A:** Some limitations: it's one small dataset, not a real money scanner. Our specimen grouping is a guess from file order. All samples share one pool of notes, so the error bars are a bit optimistic. And 270 test notes is too few to rank methods.

---

### Slide 11, Takeaways (4:03) M then A

**M:** So, our takeaways: when accuracy is saturated, ask how much data each method needs. With few notes the low-variance model wins, with more the flexible one does, the baseline's plateau is bias, and kNN's win isn't leakage.

**A:** Thanks for watching!

*(ends around 4:20 at a normal pace, 4:40 if you speak slowly; about 650 words)*

---

## How to record it

1. **Practise once with a timer.** If you go over 4:45, cut a sentence or two. Five minutes is a hard limit.
2. **Open the slides as a slideshow.** Either file works:
   - `slides.pptx`: double-click and it opens in Keynote or PowerPoint. Press **Play** (Keynote) or **Slide Show > From Beginning** (PowerPoint). Arrow keys move between slides. Your lines are already in each slide's speaker notes, so the presenter view shows the script.
   - `slides.pdf`: Adobe Acrobat opens it straight into full screen. In macOS Preview, use **View > Slideshow** (Shift-Cmd-F).
3. **Record a screen share of the slides with both your voices.** That's all the course asks for: every member has to speak. Two easy ways:
   - **Zoom:** both join a call, one of you shares `slides.pdf` full screen, press Record. Each of you unmutes for your parts.
   - **Same room:** open the slides full screen and record with QuickTime (File > New Screen Recording, microphone on) or with Canvas Studio's screen recorder.
4. **Turning the camera on is optional.** A small webcam bubble is nice but not required.
5. **Upload it** as an *unlisted* YouTube video, or to Canvas Studio or Panopto, and copy the link.
6. **Send the link to Maanas** (or paste it into the chat with Claude). It goes in `paper/main.tex`, line 28: `\def\videourl{https://...}`. Rebuild the paper, and the link appears under your names on page 1.
