from time import sleep
from pong_rl_environment import pong_environment
import deepQ_agent
import random
import pong_human_original
import tensorflow as tf
import matplotlib.pyplot as plt

SLEEP_TIME=0
#print("GPUs available:", tf.config.list_physical_devices('GPU'))
scores={}
try:
    user=input("Human vs AI or AI vs AI? (H/A)")
    if user=="H":
        env=pong_environment(render=True)
        agent=deepQ_agent.my_agent(6,3,loadmodel=True,filename="pong.keras")

        next_step=2
        i=0
        while True:
            positiondata, reward, rewardleft, done=env.one_step(next_step)#do nothing to get data
            positiondata.pop(5) #pop usless data (paddle velocity)
            positiondata.pop(6) 
            next_step=agent.get_action(positiondata) #positondata
            next_positiondata, reward, rewardleft, done=env.one_step(next_step)
            next_positiondata.pop(5) #pop usless data (paddle velocity)
            next_positiondata.pop(6)

            agent.memory.append((positiondata,next_step,reward,next_positiondata,done))
            i+=1
            if i>=10: #train moddel every 10 decisions
                agent.train()
                i=0
            sleep(SLEEP_TIME)

    elif user=="A":
        env=pong_environment(render=True)
        agent_l=deepQ_agent.my_agent(6,3,loadmodel=True,filename="l_pong.keras")
        agent_r=deepQ_agent.my_agent(6,3,loadmodel=True,filename="pong.keras")

        next_step_l=2
        next_step_r=2
        i=0
        while True:
            positiondata, rewardright, rewardleft, done=env.one_step(human=False,actionleftpaddle=next_step_l,actionrightpaddle=next_step_r)
            positiondata.pop(5)
            positiondata.pop(6)
            next_step_l=agent_l.get_action(positiondata)
            next_step_r=agent_r.get_action(positiondata)
            next_positiondata, rewardright, rewardleft, done=env.one_step(human=False,actionleftpaddle=next_step_l,actionrightpaddle=next_step_r)
            next_positiondata.pop(5)
            next_positiondata.pop(6)
            agent_l.memory.append((positiondata,next_step_l,rewardleft,next_positiondata,done))
            agent_r.memory.append((positiondata,next_step_r,rewardright,next_positiondata,done))
            i+=1
            if i>=10:
                agent_l.train()
                agent_r.train()
                i=0
                if agent_l.step%100==0 and agent_l.step!=0:
                    print("Left score: ", env.left_score,"Right score:", env.right_score)
                    scores[agent_l.step]=env.left_score+env.right_score
            sleep(SLEEP_TIME)

    else:
        print("Please enter H or A")
        exit()

except KeyboardInterrupt:
    x = list(scores.keys())
    y = list(scores.values())
    plt.bar(x, y)
    plt.xticks(x)
    plt.xlabel("Step")
    plt.ylabel("Score")
    plt.title("Scores pro Step")

    plt.grid(axis='y')
    plt.show()


#start
#do nothing (get data)
#get action (state)
#do action
#append to memory

