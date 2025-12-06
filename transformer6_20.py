import torch
import torch.nn as nn
from functools import partial
from collections import OrderedDict


# def drop_path(x,drop_prob:float = 0.,training:bool = False)
#     if drop_prob ==0. or not training:
#         return x
#     keep_prob = 1 - drop_prob
#     shap




class PatchEmbed(nn.Module):
    def __init__(self,beat_size=651,patch_size=21,in_c=12,embed_dim=21*12,norm_layer=None):
        super().__init__()
        beat_size = (beat_size,)
        patch_size =  (patch_size,)
        self.beat_size = beat_size
        self.patch_size = patch_size
        self.grid_size = (beat_size[0]//patch_size[0],)#651/21=31
        self.num_patches = self.grid_size[0]

        self.proj = nn.Conv1d(in_channels=in_c,out_channels=embed_dim,kernel_size=patch_size,stride=patch_size)#12*651->252*31
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()#不做任何操作

    def forward(self,x):
        # print(x.shape)
        # B,C,W = x.shape
        # assert W == self.beat_size, \
        # f"input beats size ({W}) doesnt match model({self.beat_size})."

        # transpose: [b,c,w]->[b,w,c]

        x = self.proj(x).transpose(1,2) #31*252
        x = self.norm(x)
        return x


class Attention(nn.Module):
    def __init__(self,
                 dim,#输入token的dim252
                 num_heads=0,
                 qkv_bias=False,
                 qk_scales=None,
                 attn_drop_ratio=0.,
                 proj_drop_ratio=0.
                 ):
        super(Attention,self).__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads  #252/7=36
        self.scale = qk_scales or head_dim**-0.5   #用qk_scales 或计算36开方
        self.qkv = nn.Linear(dim,dim*3,bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop_ratio)
        self.proj = nn.Linear(dim,dim)
        self.proj_drop = nn.Dropout(proj_drop_ratio)

    def forward(self,x):
        #[batchsize,num_patches+1,total_embed_dim]   (31+1)*252
        B,N,C = x.shape
        #qkv:->[batchsize,num_patches+1,3*total_embed_dim]  (31+1)*756
        #reshape:->[batchsize,num_patches+1,3,num_heads,tembed_dim_per_head]    32,3,7,36
        #permute:->[3,batchsize,num_heads,num_patches+1,tembed_dim_per_head]    3,?,7,32,36
        qkv=self.qkv(x).reshape(B,N,3,self.num_heads,C//self.num_heads).permute(2,0,3,1,4)
        #[batchsize,num_heads,num_patches+1,tembed_dim_per_head]
        q,k,v=qkv[0],qkv[1],qkv[2]#?,7,32,36


        #tranpose:->[batchsize,num_heads,tembed_dim_per_head,num_patches+1]
        #@:MATMUL，实际上是点乘->[batchsize,num_heads,num_patches+1,num_patches+1]
        attn = (q @ k.transpose(-2,-1)) * self.scale  #?,7,32,32
        attn = attn.softmax(-1)#每一行加起来是1
        attn = self.attn_drop(attn)

        #@:multiply->[batchsize,num_heads,num_patches+1,embed_dim_per_head]?,7,32,36
        #tranpose:->[batchsize,num_patches+1,num_heads,embed_dim_per_head]?,32,7,36
        #reshape:->[batchsize,num_patches+1,total_embed_dim]?,32,252
        x = (attn@v).transpose(1,2).reshape(B,N,C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Mlp(nn.Module):

    def __init__(self,in_features,hidden_features=None,out_features=None,act_layer=nn.GELU,drop=0.):
        super().__init__()
        out_features= out_features or in_features#有传入  就用out_features，没有就用in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features,hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features,out_features)
        self.drop = nn.Dropout(drop)

    def forward(self,x):
        x=self.fc1(x)
        x=self.act(x)
        x=self.drop(x)
        x=self.fc2(x)
        x=self.drop(x)
        return x

class Block(nn.Module):
    def __init__(self,
                 dim,
                 num_heads,
                 mlp_ratio = 4.,
                 qkv_bias = False,
                 qk_scales =None,
                 drop_ratio = 0.,
                 attn_drop_ratio = 0.,
                 drop_path_ratio = 0.,
                 act_layer = nn.GELU(),
                 norm_layer = nn.LayerNorm
                 ):
        super(Block,self).__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim,num_heads=num_heads,qkv_bias=qkv_bias,qk_scales=qk_scales,
                              attn_drop_ratio=attn_drop_ratio,proj_drop_ratio=drop_ratio)
        #note:drop path for stochastic  depth(随即深度), we shall see if thhis is better than dropout here
        # self.drop_path = DropPath(drop_path_ratio) if drop_path_ratio > 0.  else nn.Identity()
        self.drop_path = nn.Dropout(drop_path_ratio) if drop_path_ratio > 0.  else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features = dim,hidden_features = mlp_hidden_dim,act_layer=act_layer,drop=drop_ratio)

    def forward(self,x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class VisionTransformer(nn.Module):
    # def __init__(self,beat_size=651,patch_size=21,in_c=12, num_classes=12,
    #              embed_dim=21*12,depth=2,num_heads=6,mlp_ratio=4.0,qkv_bias=True,
    #              qk_scale=None,representation_size=None,distilled=False,drop_ratio=0.,
    #              attn_drop_ratio=0.,drop_path_ratio=0.,embed_layer=PatchEmbed,
    #              norm_layer=None,act_layer=None
    #              ):
    def __init__(self,beat_size=651,patch_size=21,in_c=12, num_classes=6,#(2024.10.20由12修改为6）
                 embed_dim=21*12,depth=2,num_heads=6,mlp_ratio=4.0,qkv_bias=True,
                 qk_scale=None,representation_size=None,distilled=False,drop_ratio=0.,
                 attn_drop_ratio=0.,drop_path_ratio=0.,embed_layer=PatchEmbed,
                 norm_layer=None,act_layer=None
                 ):
        #representation_size：MLP Head中pre-logits
        super(VisionTransformer,self).__init__()
        self.num_classes = num_classes
        self.num_features = self.embed_dim = embed_dim
        self.num_tokens = 2 if distilled else 1   #distilled无效  所以为1
        norm_layer =norm_layer or partial(nn.LayerNorm,eps=1e-6)#用partial方法传入默认参数eps
        act_layer = act_layer or nn.GELU

        self.patch_embed = embed_layer(beat_size=beat_size,patch_size=patch_size,in_c=in_c,embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1,1,embed_dim))  #1*1*252 batch*1*252  可训练参数  零矩阵初始化
        self.dist_token = nn.Parameter(torch.zeros(1,1,embed_dim)) if distilled else None   #使用不到
        self.pos_embed = nn.Parameter(torch.zeros(1,num_patches+self.num_tokens,embed_dim))  #position embedding  32*252 可训练的位置编码
        self.pos_drop = nn.Dropout(p=drop_ratio)    #position embedding后的dropout

        dpr = [x.item() for x in torch.linspace(0,attn_drop_ratio,depth)]  #stochastic depth decay rule

        self.blocks = nn.Sequential(*[
            Block(dim=embed_dim,num_heads=num_heads,mlp_ratio=mlp_ratio,qkv_bias=qkv_bias,qk_scales=qk_scale,
                  drop_ratio=drop_ratio,attn_drop_ratio=attn_drop_ratio, drop_path_ratio=dpr[i],
                  norm_layer=norm_layer,act_layer=act_layer)
            for i in range(depth)
        ])
        self.norm = norm_layer(embed_dim)   #transformer encoder 之后的layer Norm

        #Representation layer
        if representation_size and not distilled:   #representation_size 与mlp中的prelogits有关
            self.has_logits = True
            self.num_features = representation_size
            self.pre_logits = nn.Sequential(OrderedDict([
                ("fc",nn.Linear(embed_dim,representation_size)),
                ("act",nn.Tanh())
            ] ))
        else:
            self.has_logits = False
            self.pre_logits = nn.Identity()    #不做任何操作

        #classifier head  mlp的全连接层
        self.head = nn.Linear(self.num_features,num_classes) if num_classes > 0 else nn.Identity()
        self.head_dist = None
        if distilled:   #与vit模型无关
            self.head_dist = nn.Linear(self.embed_dim,self.num_classes) if num_classes > 0 else nn.Identity()

        #weight_qq init  ????????
        nn.init.trunc_normal_(self.pos_embed,std=0.02)
        if self.dist_token is not None:
            nn.init.trunc_normal_(self.dist_token,std=0.02)
        nn.init.trunc_normal_(self.cls_token,std=0.02)
        self.apply(_init_vit_weights)

    def forward_features(self,x):
        # print(x.shape)
        #[B,C,H,W] -> [B,num_patches,embed_dim]
        x = self.patch_embed(x)   #[B*31*252]
        # print(x.shape)
        #[1,1,252] ->[B,1,252]
        cls_token = self.cls_token.expand(x.shape[0],-1,-1)  #[B*1*252]
        # print(cls_token.shape)
        if self.dist_token is None:    #走这一分支
            x = torch.cat((cls_token,x),dim=1)  #[B,32,252]
        else:
            x = torch.cat((cls_token,self.dist_token.expand(x.shape[0],-1,-1),x),dim=1)
        # print(self.pos_embed.shape)
        x = self.pos_drop(x + self.pos_embed)  #position embedding torch.Size([50, 32, 252])
        x = self.blocks(x)  #12个encoder block   torch.Size([50, 32, 252])
        x = self.norm(x)    #layer norm   torch.Size([50, 32, 252])
        if self.dist_token is None:
            return self.pre_logits(x[:,0])   #取cls_token   identity 对他不做任何操作 torch.Size([50, 252])
            # return x
        else:
            return x[:,0],x[:,1]

    def forward(self,x):
        x=x.reshape(-1,12,651)
        x = self.forward_features(x)
        if self.head_dist is not None:   #不走这一分支
            x,x_dist = self.head(x[0]),self.head_dist(x[1])
            if self.training and not torch.jit.is_scripting():
                return x,x_dist
            else:
                return (x+x_dist)/2
        else:      #走这一分支
            x = self.head(x)
        return x

def _init_vit_weights(m):
    #vit weight_qq initialization  , param  m:module
    if isinstance(m,nn.Linear):
        nn.init.trunc_normal_(m.weight,std=.01)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m,nn.Conv1d):
        nn.init.kaiming_normal_(m.weight,mode="fan_out")
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m,nn.LayerNorm):
        nn.init.zeros_(m.bias)
        nn.init.ones_(m.weight)






if __name__ == '__main__':
    # pat=PatchEmbed()
    msqnn=VisionTransformer()
    input=torch.ones(50,7812)
    # print(input.size())
    # output1=pat(input)
    output2=msqnn(input)
    # print(output1.shape)
    print(output2.shape)

