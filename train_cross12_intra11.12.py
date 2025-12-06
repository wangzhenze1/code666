

import scipy.io as scio
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader
from transformer6_20 import *
import numpy as np
import torch
import time
from collections import Counter

import matplotlib.pyplot as plt
train_data1= np.load(r"D:\BaiduNetdiskDownload\interdata\inter_train_data1fold.npy")
print(train_data1.shape)
train_data2= np.load(r"D:\BaiduNetdiskDownload\interdata\inter_train_data2fold.npy")
print(train_data2.shape)
train_data3= np.load(r"D:\BaiduNetdiskDownload\interdata\inter_train_data3fold.npy")
print(train_data3.shape)
train_data4= np.load(r"D:\BaiduNetdiskDownload\interdata\inter_train_data4fold.npy")
# print(train_data4.shape)
train_data5= np.load(r"D:\BaiduNetdiskDownload\interdata\inter_train_data5fold.npy")

train_label1= np.load(r"D:\BaiduNetdiskDownload\interdata\inter_train_locate_label1fold.npy")
train_label2= np.load(r"D:\BaiduNetdiskDownload\interdata\inter_train_locate_label2fold.npy")
train_label3= np.load(r"D:\BaiduNetdiskDownload\interdata\inter_train_locate_label3fold.npy")
train_label4= np.load(r"D:\BaiduNetdiskDownload\interdata\inter_train_locate_label4fold.npy")
train_label5= np.load(r"D:\BaiduNetdiskDownload\interdata\inter_train_locate_label5fold.npy")

# PTB_DATA1 = np.load(r"E:\py code\msq\3.10\23.5.22\inter_test_data1fold.npy")
# PTB_DATA2 = np.load(r"E:\py code\msq\3.10\23.5.22\inter_test_data2fold.npy")
# PTB_DATA3 = np.load(r"E:\py code\msq\3.10\23.5.22\inter_test_data3fold.npy")
# PTB_DATA4 = np.load(r"E:\py code\msq\3.10\23.5.22\inter_test_data4fold.npy")
# PTB_DATA5 = np.load(r"E:\py code\msq\3.10\23.5.22\inter_test_data5fold.npy")

# PTB_label1 = np.load(r"E:\py code\msq\3.10\23.5.22\inter_test_label1fold.npy")
# PTB_label2 = np.load(r"E:\py code\msq\3.10\23.5.22\inter_test_label2fold.npy")
# PTB_label3 = np.load(r"E:\py code\msq\3.10\23.5.22\inter_test_label3fold.npy")
# PTB_label4 = np.load(r"E:\py code\msq\3.10\23.5.22\inter_test_label4fold.npy")
# PTB_label5 = np.load(r"E:\py code\msq\3.10\23.5.22\inter_test_label5fold.npy")
# print(PTB_label1)
# print(PTB_label2)
# print(PTB_label3)

# for i in range(12138):
# plt.plot(train_data4[12136,:])
# plt.show()



train_data4= np.delete(train_data4, np.s_[12137:12150], axis=0)
train_data = np.concatenate((train_data1,train_data2,train_data3,train_data4,train_data5,), axis=0)
# train_data = np.concatenate((train_data1,train_data4[12137:12140,:]), axis=0)
# train_data = np.concatenate((train_data1,train_data4), axis=0)
# print(train_data.shape)

train_label4= np.delete(train_label4, np.s_[12137:12150])
train_label=np.concatenate((train_label1,train_label2,train_label3,train_label4,train_label5,), axis=0)

train_label=list(train_label)

# counter = Counter(train_label)
# print(counter)

# train_label=np.concatenate((train_label1,train_label4[12137:12140]), axis=0)
# train_label=np.concatenate((train_label1,train_label4), axis=0)
# print(train_label.shape)
# print(train_label)
validation_data = np.load(r"D:\BaiduNetdiskDownload\interdata\inter_test_data1fold.npy")
validation_data = np.load(r"D:\BaiduNetdiskDownload\interdata\inter_test_data2fold.npy")
validation_data = np.load(r"D:\BaiduNetdiskDownload\interdata\inter_test_data3fold.npy")
validation_data = np.load(r"D:\BaiduNetdiskDownload\interdata\inter_test_data4fold.npy")
validation_data = np.load(r"D:\BaiduNetdiskDownload\interdata\inter_test_data5fold.npy")
validation_label =np.load(r"D:\BaiduNetdiskDownload\interdata\inter_test_locate_label1fold.npy")
validation_label =np.load(r"D:\BaiduNetdiskDownload\interdata\inter_test_locate_label2fold.npy")
validation_label =np.load(r"D:\BaiduNetdiskDownload\interdata\inter_test_locate_label3fold.npy")
validation_label =np.load(r"D:\BaiduNetdiskDownload\interdata\inter_test_locate_label4fold.npy")
validation_label =np.load(r"D:\BaiduNetdiskDownload\interdata\inter_test_locate_label5fold.npy")
validation_label= list(validation_label)
counter = Counter(validation_label)
print(counter)


# test_data=np.load(r"E:\py code\msq\ptb_xl\11\22\xl_test_data.npy")
# test_label=np.load(r"E:\py code\msq\ptb_xl\11\22\xl_test_label.npy")
# test_data=np.concatenate((PTB_DATA1,PTB_DATA2,PTB_DATA3,PTB_DATA4,PTB_DATA5), axis=0)
# test_label=np.concatenate((PTB_label1,PTB_label2,PTB_label3,PTB_label4,PTB_label5), axis=0)

# print(test_data.shape)
# print(test_label.shape)
# print(test_label)
# for i in range(65000):
#     plt.plot(train_data[i,:])
#     plt.show()


# train_data = np.load(r"E:\py code\msq\1.11\inter_detect_npy\inter_train_data2fold.npy")
# train_label=np.load(r"E:\py code\msq\1.11\inter_locate_npy\inter_train_locate_label2fold.npy")
# test_data=np.load(r"E:\py code\msq\1.11\inter_detect_npy\inter_test_data2fold.npy")
# test_label=np.load(r"E:\py code\msq\1.11\inter_locate_npy\inter_test_locate_label2fold.npy")

train_data=torch.tensor(train_data)
train_label=torch.tensor(train_label)
validation_data=torch.tensor(validation_data)
validation_label=torch.tensor(validation_label)
# test_data=torch.tensor(test_data)
# test_label=torch.tensor(test_label)

train_set= torch.utils.data.TensorDataset(train_data,train_label)
train_set_size=len(train_set)
validation_set= torch.utils.data.TensorDataset(validation_data,validation_label)
validation_set_size=len(validation_set)
# test_set= torch.utils.data.TensorDataset(test_data,test_label)
# test_set_size=len(test_set)
print(train_set_size)
print(validation_set_size)
# print(test_set_size)
train_dataloader=DataLoader(train_set,batch_size=32,shuffle=True)#打包
validation_dataloader=DataLoader(validation_set,batch_size=32,shuffle=False)
# test_dataloader=DataLoader(test_set,batch_size=32,shuffle=False)

msqnn=VisionTransformer()

# msqnn.load_state_dict(torch.load(r'E:\py code\msq\23.3.16\model_ll\msqnn_9.pth'))
msqnn.cuda()
# loss_fn=nn.CrossEntropyLoss(weight_qq=torch.FloatTensor([0.95,0.05]))#损失函数
loss_fn=nn.CrossEntropyLoss()#损失函数
loss_fn=loss_fn.cuda()

LR=0.001
#记录训练的轮数

epoch=10
optim=torch.optim.Adam(msqnn.parameters(),lr=LR, betas=(0.9, 0.999), eps=1e-08)#优化器
# optim=torch.optim.SGD(msqnn.parameters(),momentum=0.99,lr=0.1,)#优化器
# optim=torch.optim.SGD(msqnn.parameters(),momentum=0.99,lr=0.001,weight_decay=0.001)#优化器

# def adjust_learning_rate1(optimizer, epoch):
#     # lr = LR / (10** (epoch // 25))
#     lr = LR / 5
#     for param_group in optimizer.param_groups:
#         param_group['lr'] = lr
# def adjust_learning_rate2(optimizer, epoch):
#     # lr = LR / (10** (epoch // 25))
#     lr = LR / 25
#     for param_group in optimizer.param_groups:
#         param_group['lr'] = lr




#记录训练的次数
total_train_step=0
total_validation_step=0
total_test_step=0


#添加tenserboard
writer= SummaryWriter("logs")


list_trainloss=[]
list_trainacc=[]
list_validationloss=[]
list_validationacc=[]
list_testloss=[]
list_testacc=[]


for i in range(epoch):
    print("第{}轮:".format(i+1))



    print("Epoch:{}  Lr:{:.2E}".format(i+1,optim.state_dict()['param_groups'][0]['lr']))

    msqnn.train()#只有dropout，batchnorm等时候，需要用这个
    total_accuracy_train=0.0
    running_loss=0.0
    for batch_idx, data in enumerate(train_dataloader):
    #for data in train_dataloader:
        ecgs,targets=data
        ecgs=ecgs.cuda()
        targets=targets.cuda()

        ecgs=ecgs.to(torch.float32)
        #print(ecgs.shape)
        ecgs=torch.unsqueeze(ecgs,1)
        #print(ecgs.shape)
        outputs=msqnn(ecgs)
        # print(outputs)  #注释了这个
        #print(outputs.shape)
        # outputs=torch.squeeze(outputs,1)
        # print(outputs.shape)

        result_loss=loss_fn(outputs,targets.long())#计算loss 目标函数值
        # print(result_loss)
        running_loss=running_loss+result_loss
        # print(running_loss)
        accuracy_train = (outputs.argmax(1)==targets).sum()
        #print(outputs.argmax(1)==targets)
        total_accuracy_train=total_accuracy_train+accuracy_train

        optim.zero_grad()#将梯度置零
        result_loss.backward()#反向传播读取梯度
        optim.step()#用优化器对参数调优 函数自变量
        #print(result_loss)
    total_train_step=total_train_step+1
        #if total_train_step%100==0:
    #print("训练次数：{},loss:{}".format(total_train_step,running_loss))


    print("整体训练集上的loss:{}".format(running_loss))
    print("整体训练集上的正确率：{}".format(total_accuracy_train/train_set_size))
    writer.add_scalar("train_loss",running_loss,total_train_step+1)
    writer.add_scalar("train_accuracy",total_accuracy_train/train_set_size,total_train_step+1)
    list_trainloss.append(running_loss)
    list_trainacc.append(total_accuracy_train/train_set_size)
        #running_loss=running_loss+result_loss #所有数据的损失综合

    #print(running_loss)

    torch.save(msqnn.state_dict(),"model_ll/msqnn_{}.pth".format(i))
    print("模型已经保存")

    msqnn.eval()#只有dropout，batchnorm等时候，需要用这个
    total_validation_loss = 0
    total_validation_accuracy = 0
    con_T=np.zeros((6,6))
    con_T=con_T.astype(np.int16)

    # con_T=np.zeros((12,12))

    # con_T.dtype='int'
    # con_T=con_T.astype(np.int16)
    # print(con_T)
    #   (con_T.shape)

    start=time.time()
    with torch.no_grad():
        for data in validation_dataloader:
            ecgs,targets=data
            ecgs=ecgs.cuda()
            targets=targets.cuda()
            ecgs=ecgs.to(torch.float32)

            ecgs=torch.unsqueeze(ecgs,1)
            outputs= msqnn(ecgs)
            #outputs=torch.squeeze(outputs,1)

            loss=loss_fn(outputs,targets.long())
            total_validation_loss=total_validation_loss +loss
            #print(outputs)
            #print(ecgs)
            accuracy = (outputs.argmax(1)==targets).sum()
            # print(outputs.argmax(1),targets)
            total_validation_accuracy= total_validation_accuracy + accuracy
            for i in range(len(targets)):
                con_T[outputs.argmax(1)[i],targets[i]]=con_T[outputs.argmax(1)[i],targets[i]]+1
    end = time.time()
    sum_t = end-start
    print('time cost', sum_t, 's')
    print("整体验证集上的loss：{}".format(total_validation_loss))
    print("整体验证集上的正确率：{}".format(total_validation_accuracy / validation_set_size))
    print(con_T)
    # print(con_T)
    writer.add_scalar("validation_loss",total_validation_loss,total_validation_step+1)
    writer.add_scalar("validation_accuracy", total_validation_accuracy/ validation_set_size, total_validation_step + 1)
    if 0.995>(total_validation_accuracy / validation_set_size)>0.99:
        adjust_learning_rate1(optim,i+1)
    if (total_validation_accuracy / validation_set_size)>0.995:
        adjust_learning_rate2(optim,i+1)


    total_validation_step=total_validation_step+1





    #
    # msqnn.eval()#只有dropout，batchnorm等时候，需要用这个
    # total_test_loss = 0
    # total_test_accuracy = 0
    #
    #
    # con_T1=np.zeros((6,6))
    #
    # # con_T.dtype='int'
    # con_T1=con_T1.astype(np.int16)
    # # print(con_T)
    # # print(con_T.shape)
    # start=time.time()
    # with torch.no_grad():
    #     for data in test_dataloader:
    #         ecgs,targets=data
    #         ecgs=ecgs.cuda()
    #         targets=targets.cuda()
    #         ecgs=ecgs.to(torch.float32)
    #
    #         ecgs=torch.unsqueeze(ecgs,1)
    #         outputs= msqnn(ecgs)
    #         #outputs=torch.squeeze(outputs,1)
    #
    #         loss=loss_fn(outputs,targets.long())
    #         total_test_loss=total_test_loss +loss
    #         #print(outputs)
    #         #print(ecgs)
    #         accuracy = (outputs.argmax(1)==targets).sum()
    #         # print(outputs.argmax(1),targets)
    #         total_test_accuracy= total_test_accuracy + accuracy
    #         for i in range(len(targets)):
    #             # print(len(targets))
    #             # print(i)
    #             # print(outputs.argmax(1)[i])
    #             # print(targets[i])
    #             con_T1[outputs.argmax(1)[i],targets[i]]=con_T1[outputs.argmax(1)[i],targets[i]]+1
    # end = time.time()
    # sum_t = end-start
    # print('time cost', sum_t, 's')
    # print("整体测试集上的loss：{}".format(total_test_loss))
    # print("整体测试集上的正确率：{}".format(total_test_accuracy / test_set_size))
    # print(con_T1)
    # writer.add_scalar("test_loss",total_test_loss,total_test_step+1)
    # writer.add_scalar("test_accuracy", total_test_accuracy / test_set_size, total_test_step + 1)
    #
    # total_test_step=total_test_step+1

    list_trainloss.append(running_loss)
    del list_trainloss[-1]
    list_trainacc.append(total_accuracy_train/train_set_size)
    del list_trainacc[-1]
    list_validationloss.append(total_validation_loss)
    list_validationacc.append(total_validation_accuracy / validation_set_size)
    # list_testloss.append(total_test_loss)
    # list_testacc.append(total_test_accuracy / test_set_size)





writer.close()
with torch.no_grad():
    print(list_trainloss)
    print(list_trainacc)
    print(list_validationloss)
    print(list_validationacc)
    # print(list_testloss)
    # print(list_testacc)







